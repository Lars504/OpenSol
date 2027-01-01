"""Mode ports of em_fdtd_3d on a plane normal to x, y or z: A5 cross-section modes (physics.em.cross_section_modes) of
one cell layer, the one-sided TFSF ModeSource3D, the ModeMonitor3D decomposition and their result dicts."""
# Port frame: normal axis d, transverse (u, v) = ((d + 1) % 3, (d + 2) % 3) = the solver's local (x, y), local z = d
# (cyclic: right-handed). A layer of a 3D array in (u, v) order is the grid slice, transposed for d = 1 (_plane). The
# engine3d layout projects onto the solver layout (E_u / H_v on hi-u faces, E_v / H_u on hi-v faces, E_d and mu at the
# cell): materials = the layer's cells (eps_r - j sigma_e / (omega eps0) + pole chi, mu_r, PEC from the material table).
# Solved at the numerical frequency (2/dt) sin(omega dt/2) with the materials at omega: the solver's beta is then the
# discrete K = (2/D) sin(beta_d D/2) of the normal spacing D, so beta_d = (2/D) arcsin(K D/2) (n_eff = beta_d / k0).
# Boundaries: cpml / periodic faces as such (a periodic axis with its Bloch k: the Bloch mode at that k, which the
# source drives into the real set like a dipole; DFT monitors read its +k response), pec / pmc faces as natural ends
# (a pec wall's layer is PEC cells); the engine still updates the last E face row of a non-periodic axis, which the
# solver drops: a mode reaching a pec / pmc face is approximate there. A plane (PlaneFlux3D) reads E averaged across it (cos(beta_d D/2) of the centre field) and
# H on it, so a mode of solver power 1 W reads cos(omega dt/2) cos(beta_d D/2) W of discrete flux: the source scales by
# its inverse at f0 (a P W source reads P on flux planes), the monitor reports that flux-equivalent power.
# Turned crystals (eps_uv alone: a principal axis along d; tensor_update3d refuses any other tilt at a port): the layer
# matrix N = Xi - diag(1 / eps_f) of the stepped update (TensorUpdate3D.layer_coupling) enters the mode problem
# (cross_section_modes, "In-plane off-diagonal permittivity"), so the discrete modes, beta_d and both amplitudes keep
# their formulas; Xi is symmetric in the face areas, so the unconjugated overlaps stay orthogonal. The incident H curl i
# of the source goes through Xi like every curl: E_u += cb_u i_u + (dt / eps0) (N i)_u, folded into the incident planes
# as i + (dt / eps0) (N i) / cb. Left at the plane: float32 round-off, as beside diagonal media.
# Transverse range (one guide of several on a plane): `span` = port_span's cell ranges per local axis; the mode is
# solved on those cells only, a cut side is a natural end (no PML, no periodic wrap) one cell outside the range, a side
# that is not cut keeps the full plane's boundary. The mode must have decayed at a cut side (_CUT_WARN_FRACTION).
import cmath
import hashlib
import math
from dataclasses import dataclass, replace

import numpy as np
from ...core.backend import cp, to_host
from ...core.kernels import raw_twin
from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver

from ...core.constants import C0, DTYPE, EPS0, MU0
from ..em.boundaries import BCType
from ..em.cross_section_modes import CrossSectionMaterials, mode_overlap, solve_cross_section_modes
from ..em.eigenfrequency import PML_WARN_FRACTION
from ..em.materials import POLE_AXES, poles_along
from ..em.mode_ports import _quadrature_warnings
from ..em.results import _normalizing_spectrum, _per_cw, shared_waveform_spectrum
from .boundaries3d import AXES
from .monitors3d import PlaneFlux3D

MODE_DIRECTIONS = ('positive', 'negative')
MODE_TABLE_COLUMNS = ('mode_number', 'n_eff', 'n_eff_imag', 'loss_db_per_cm', 'te_fraction', 'effective_area',
                      'pml_fraction', 'selected')
MODE_TABLE_UNITS = ('1', '1', '1', 'dB/cm', '1', 'm^2', '1', '')
_TRACKING_WARN_OVERLAP = 0.9   # monitor: a followed mode overlapping its neighbour frequency's below this warns
_CUT_WARN_FRACTION = 1e-2      # a mode whose transverse E at a cut side exceeds this part of its peak warns
_PARTNER_BETA_RTOL = 1e-4      # monitor under Bloch k_t: |beta(-k_t) - beta(k_t)| / |beta| above this warns
_NOT_SOLVED = 'mode not solved yet: finalize or step first'
AXIS_PERMITTIVITY = ('eps_xx', 'eps_yy', 'eps_r')   # MaterialGrid array of E_x / E_y / E_z (eps_r if not allocated)
_PAIR_THREADS = 256

# Both corrections of one kind (H_u / H_v or E_u / E_v, same layer) in one launch: plane sample n = a n_v + b sits at
# base + a stride_u + b stride_v of its float32 field; coefficient / incident planes contiguous in (u, v) order.
_mode_port_pair_3d_gpu = cp.RawKernel(r'''
typedef long long idx_t;
extern "C" __global__
void mode_port_pair_3d(float* __restrict__ field_a, float* __restrict__ field_b,
                       const float* __restrict__ coef_a, const float* __restrict__ coef_b,
                       const float* __restrict__ re_a, const float* __restrict__ im_a,
                       const float* __restrict__ re_b, const float* __restrict__ im_b,
                       idx_t base, int n_u, int n_v, idx_t stride_u, idx_t stride_v, float signal, float quadrature)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n_u * n_v) return;
    int a = n / n_v, b = n - a * n_v;
    idx_t o = base + (idx_t)a * stride_u + (idx_t)b * stride_v;
    field_a[o] += coef_a[n] * (re_a[n] * signal + im_a[n] * quadrature);
    field_b[o] += coef_b[n] * (re_b[n] * signal + im_b[n] * quadrature);
}
''', 'mode_port_pair_3d')


def _mode_port_pair_3d_host(field_a, field_b, coef_a, coef_b, re_a, im_a, re_b, im_b, base, n_u, n_v, stride_u,
                            stride_v, signal, quadrature):
    for field, coef, re, im in ((field_a, coef_a, re_a, im_a), (field_b, coef_b, re_b, im_b)):
        flat = field.reshape(-1)
        item = flat.itemsize
        plane = np.lib.stride_tricks.as_strided(flat[int(base):], shape=(int(n_u), int(n_v)),
                                                strides=(int(stride_u) * item, int(stride_v) * item))
        plane += coef * (re * signal + im * quadrature)


_mode_port_pair_3d = raw_twin('em3d.mode_port_pair', _mode_port_pair_3d_gpu, _mode_port_pair_3d_host)


def port_axes(normal_axis):
    """(u, v) transverse grid axes of a port normal to normal_axis (the solver's local x, y)."""
    return (normal_axis + 1) % 3, (normal_axis + 2) % 3


def _plane(array, normal_axis, index):
    """View of layer `index` along normal_axis in (u, v) order (cupy or numpy)."""
    key = [slice(None)] * 3
    key[normal_axis] = int(index)
    plane = array[tuple(key)]
    return plane.T if normal_axis == 1 else plane


def port_span(edge_ranges, normal_axis, shape, window):
    """Transverse cell ranges of a port restricted to edge_ranges {grid axis: (first, last) cell edge}: ((start, stop,
    lo cut, hi cut) of u, the same of v), or None when no side is cut (the whole plane). A side is cut when its edge
    lies inside `window` (per axis (first, last) window edge); a cut side keeps one cell beyond its edge (the plane
    monitor samples the face on the edge), any other side reaches the end of the grid."""
    spans = []
    for axis in port_axes(normal_axis):
        first, last = edge_ranges.get(axis) or window[axis]
        if not window[axis][0] <= first < last <= window[axis][1]:
            raise ValueError(f'port range along {AXES[axis]}: edges {first} to {last} must ascend inside the physical '
                             f'window (edges {window[axis][0]} to {window[axis][1]})')
        cut_lo, cut_hi = first > window[axis][0], last < window[axis][1]
        spans.append((max(int(first) - 1, 0) if cut_lo else 0,
                      min(int(last) + 1, int(shape[axis])) if cut_hi else int(shape[axis]), cut_lo, cut_hi))
    return tuple(spans) if any(cut_lo or cut_hi for _, _, cut_lo, cut_hi in spans) else None


def _span_cells(span):
    """(u, v) cell slices of a port_span (None: every cell)."""
    return (slice(None), slice(None)) if span is None else tuple(slice(start, stop) for start, stop, _, _ in span)


@dataclass(frozen=True)
class _PortBoundary:
    """2D boundary view of the port plane read by cross_section_modes / operators (faces: BCType or None = natural
    end, no wall)."""
    x_lo: object
    x_hi: object
    y_lo: object
    y_hi: object
    cpml_sides: dict
    cpml_npml: int
    cpml_order: int
    cpml_sigma_factor: float
    cpml_kappa_max: float
    cpml_alpha_max: float
    periodic_x: bool
    periodic_y: bool
    bloch_x: bool = False
    bloch_y: bool = False
    bloch_kx: float = 0.0
    bloch_ky: float = 0.0

    @property
    def has_bloch_phase(self) -> bool:
        """Whether a bloch axis carries k != 0 (as BoundaryConfig.has_bloch_phase)."""
        return (self.bloch_x and self.bloch_kx != 0.0) or (self.bloch_y and self.bloch_ky != 0.0)

    def bloch_phase_angles(self, period_x, period_y):
        """Wrap phases (kx Lx, ky Ly) [rad]; 0 on an axis that is not bloch (as BoundaryConfig.bloch_phase_angles)."""
        return (float(self.bloch_kx) * float(period_x) if self.bloch_x else 0.0,
                float(self.bloch_ky) * float(period_y) if self.bloch_y else 0.0)


def port_boundary(config, normal_axis, span=None):
    """_PortBoundary of the BoundaryConfig3D faces of the two transverse axes (pec / pmc -> natural ends; mirrors as
    the cross-section mirrors: the same plane, the ghost cell's inner face, and E parity, so the mode is the whole
    mirrored mode and its power the unfolded one; a periodic axis carries its Bloch k, so the mode is the Bloch mode
    the engine's wrap holds). span (port_span): a cut side is a natural end; an axis with a cut side is not periodic
    (its other side then ends there too)."""
    faces, sides = {}, {}
    cuts = [(False, False)] * 2 if span is None else [(cut_lo, cut_hi) for _, _, cut_lo, cut_hi in span]
    for local, axis, cut in zip(('x', 'y'), port_axes(normal_axis), cuts):
        for side, side_cut in zip(('lo', 'hi'), cut):
            face_type = getattr(config, f'{AXES[axis]}_{side}')
            if side_cut or (any(cut) and face_type == 'periodic'):
                face_type = None
            faces[f'{local}_{side}'] = {'cpml': BCType.CPML, 'periodic': BCType.PERIODIC,
                                        'symmetric': BCType.SYMMETRIC,
                                        'antisymmetric': BCType.ANTISYMMETRIC}.get(face_type)
            sides[f'{local}_{side}'] = face_type == 'cpml'
    u, v = port_axes(normal_axis)
    periodic_u, periodic_v = (config.periodic(AXES[axis]) and not any(cut) for axis, cut in zip((u, v), cuts))
    return _PortBoundary(**faces, cpml_sides=sides, cpml_npml=int(config.cpml_npml), cpml_order=int(config.cpml_order),
                         cpml_sigma_factor=float(config.cpml_sigma_factor),
                         cpml_kappa_max=float(config.cpml_kappa_max), cpml_alpha_max=float(config.cpml_alpha_max),
                         periodic_x=periodic_u, periodic_y=periodic_v, bloch_x=periodic_u, bloch_y=periodic_v,
                         bloch_kx=float(config.bloch_k[u]), bloch_ky=float(config.bloch_k[v]))


def axis_permittivity(materials, axis):
    """MaterialGrid permittivity array of the E component along `axis` (eps_xx / eps_yy when allocated, else eps_r)."""
    name = AXIS_PERMITTIVITY[axis]
    return getattr(materials, name if name in materials.property_names() else 'eps_r')


def port_materials(physics, normal_axis, layer, omega):
    """CrossSectionMaterials of cell layer `layer` along normal_axis at omega [rad/s] from the engine's (re-quantised)
    material tables (host; a few plane transfers; PEC cells keep the MaterialGrid values): local eps_xx / eps_yy /
    eps_zz = the E_u / E_v / E_d permittivity, sigma_e and pole chi added, mu with sigma_m."""
    materials, engine = physics.domain.materials, physics.engine
    xp = engine.xp
    omega = float(omega)
    u, v = port_axes(normal_axis)
    allocated = materials.property_names()
    ids = _plane(engine.material_id, normal_axis, layer)
    pec_cells = engine.table_eps_z[ids] < 0

    def layer_values(table, grid_array):
        """Host float64 table values of the layer (MaterialGrid array values on the PEC cells)."""
        plane = xp.asarray(_plane(grid_array, normal_axis, layer))   # parked (host) arrays: the plane moves
        return to_host(xp.where(pec_cells, plane, table[ids])).astype(np.float64)

    loss = layer_values(engine.table_sigma, materials.sigma_e) / (omega * EPS0)
    tables = (engine.table_eps_x, engine.table_eps_y, engine.table_eps_z)
    permittivities = []
    for axis in (u, v, normal_axis):
        permittivity = layer_values(tables[axis], axis_permittivity(materials, axis)).astype(np.complex128) - 1j * loss
        for pole, window, mask in poles_along(physics.dispersive_regions, POLE_AXES[axis]):
            start = window[normal_axis].start or 0
            if not start <= layer < window[normal_axis].stop:
                continue
            region = permittivity[window[u], window[v]]   # a view: += writes into permittivity
            region += complex(pole.susceptibility(omega)) * to_host(_plane(mask, normal_axis, layer - start))
        permittivities.append(permittivity)
    permeability = layer_values(engine.table_mu, materials.mu_r).astype(np.complex128)
    if 'sigma_m' in allocated:
        permeability = permeability - 1j * layer_values(engine.table_sigma_m, materials.sigma_m) / (omega * MU0)
    return CrossSectionMaterials(eps_xx=permittivities[0], eps_yy=permittivities[1], eps_zz=permittivities[2],
                                 mu=permeability, pec=to_host(pec_cells),
                                 eps_point_deltas=_smoothing_deltas(engine, normal_axis, layer, ids, pec_cells))


def _smoothing_deltas(engine, normal_axis, layer, ids, pec_cells):
    """None without subpixel face overrides, else the host float64 (n_u, n_v) eps_point_deltas of a port layer: the
    engine's averaged eps of the E_u / E_v faces minus the width-weighted mean of their two layer cells, of E_d minus
    the cell value; 0 where no override applies (none, or a face touching PEC)."""
    smoothing = engine.subpixel_smoothing
    if smoothing is None or smoothing.face_id is None:
        return None
    u, v = port_axes(normal_axis)
    xp = engine.xp
    face_ids = _plane(smoothing.face_id, normal_axis, layer)
    tables = (engine.table_eps_x, engine.table_eps_y, engine.table_eps_z)
    deltas = []
    for local, axis in enumerate((u, v, normal_axis)):
        smoothed = smoothing.plane_values(face_ids, axis)
        cells = tables[axis][ids]
        applies = (smoothed > 0) & ~pec_cells
        standard = cells
        if local < 2:   # in-plane face: the hi partner along the local axis (the cell itself at a non-periodic end)
            def partner(values, axis=axis, local=local):
                shifted = xp.roll(values, -1, axis=local)
                if not engine.periodic[axis]:
                    last = (slice(None),) * local + (-1,)
                    shifted[last] = values[last]
                return shifted
            lower, upper = (share.reshape((-1, 1) if local == 0 else (1, -1)) for share in engine.shares[axis])
            standard = lower * cells + upper * partner(cells)
            applies &= ~partner(pec_cells)
        deltas.append(to_host(xp.where(applies, smoothed - standard, 0.0)).astype(np.float64))
    return tuple(deltas)


def _materials_digest(materials) -> bytes:
    """blake2b digest of every array of a CrossSectionMaterials (shapes included): equal layers give equal modes."""
    digest = hashlib.blake2b(digest_size=16)
    arrays = [materials.eps_xx, materials.eps_yy, materials.eps_zz, materials.mu, materials.pec]
    arrays += list(materials.eps_point_deltas or ()) + list(materials.pec_cuts or ())
    if materials.in_plane is not None:
        arrays += [getattr(materials.in_plane[0], name) for name in ('indptr', 'indices', 'data')]
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.digest()


def solve_port_modes(physics, normal_axis, layer, omega, n_modes, start_vector=None, warm_guard=False,
                     reverse_bloch=False, span=None):
    """CrossSectionSolve of the layer at the FDTD numerical frequency of omega (materials at omega); within one
    calibration round (physics.port_mode_solves) ports whose layers hold equal materials share one solve per omega;
    warm_guard: a random share joins start_vector (cross_section_modes.solve_prepared_modes, E5); reverse_bloch: the
    modes at the opposite transverse Bloch k (the biorthogonal partners of ModeMonitor3D); span (port_span): the modes
    of those transverse cells only (arrays of their shape)."""
    engine = physics.engine
    u, v = port_axes(normal_axis)
    widths = (engine.widths[u], engine.widths[v])
    pml_dx = max(float(max(axis_widths[0], axis_widths[-1])) for axis_widths in widths)
    cells = _span_cells(span)
    widths = tuple(axis_widths[axis_cells] for axis_widths, axis_cells in zip(widths, cells))
    numerical_omega = 2.0 / engine.dt * math.sin(0.5 * float(omega) * engine.dt)
    materials = port_materials(physics, normal_axis, layer, omega)
    if span is not None:
        deltas = materials.eps_point_deltas
        materials = CrossSectionMaterials(
            *(getattr(materials, name)[cells] for name in ('eps_xx', 'eps_yy', 'eps_zz', 'mu', 'pec')),
            eps_point_deltas=None if deltas is None else tuple(delta[cells] for delta in deltas))
    coupling = layer_coupling(engine, normal_axis, layer, span, reverse_bloch)
    if coupling is not None:
        materials = replace(materials, in_plane=coupling)
    solves = getattr(physics, 'port_mode_solves', None)
    # same normal axis = same transverse widths and boundary; omega to 12 digits (a source f0 and a monitor frequency
    # from wavelengths may differ in the last bits); the start vector only seeds Arnoldi
    key = (int(normal_axis), f'{float(omega):.12e}', int(n_modes), _materials_digest(materials), bool(reverse_bloch),
           span)
    if solves is not None and key in solves:
        return solves[key]
    boundary = port_boundary(engine.config, normal_axis, span)
    if reverse_bloch:
        boundary = replace(boundary, bloch_kx=-boundary.bloch_kx, bloch_ky=-boundary.bloch_ky)
    # no 'eigen' role (em3d sub file): a private host SuperLU runtime, its Arnoldi on the device on the gpu backend
    eigen_solver = ArpackShiftInvertSolver(device_arnoldi=engine.xp is not np)
    solve = solve_cross_section_modes(widths, boundary, pml_dx, materials,
                                      numerical_omega, n_modes, start_vector=start_vector, eigen_solver=eigen_solver,
                                      warm_guard=warm_guard)
    if solves is not None:
        solves[key] = solve
    return solve


def layer_coupling(engine, normal_axis, layer, span, reverse_bloch=False):
    """TensorUpdate3D.layer_coupling of a port layer, None without a turned crystal in it."""
    if engine.tensor_update is None:
        return None
    return engine.tensor_update.layer_coupling(engine, normal_axis, layer, span, reverse_bloch)


def discrete_beta(mode, spacing):
    """FDTD propagation constant beta_d [1/m] of a mode solved at the numerical frequency: (2/D) arcsin(K D / 2)."""
    return 2.0 / spacing * cmath.asin(0.5 * complex(mode.beta) * spacing)


def _check_mode_number(mode_number):
    if isinstance(mode_number, bool) or not isinstance(mode_number, (int, np.integer)) or mode_number < 1:
        raise ValueError(f'mode_number must be an int >= 1 (1 = largest Re(beta^2)), got {mode_number!r}')
    return int(mode_number)


def _mode_warnings(label, mode, mode_number, span=None):
    """Warnings for a selected mode that sits largely in the transverse PML, reaches a cut side of its span or carries
    no forward power."""
    warnings = []
    cut_fraction = _cut_side_fraction(mode, span)
    if cut_fraction > _CUT_WARN_FRACTION:
        warnings.append(f'{label}: mode {mode_number} still has {cut_fraction:.1%} of its peak transverse E at a cut '
                        f'side of the transverse range (above {_CUT_WARN_FRACTION:.0%}): widen the range (a '
                        'neighbouring guide must stay outside), else the launch and the amplitudes are approximate')
    if mode.pml_fraction > PML_WARN_FRACTION:
        warnings.append(f'{label}: mode {mode_number} has {mode.pml_fraction:.1%} of its energy in the transverse PML '
                        f'(a cladding / radiation mode, or a plane too small for the guide)')
    if mode.power <= 0.0:
        warnings.append(f'{label}: mode {mode_number} carries no forward power (n_eff = {complex(mode.n_eff):.4g}: '
                        f'evanescent or backward)')
    return warnings


def _cut_side_fraction(mode, span) -> float:
    """Largest transverse |E| on the cut sides of a port_span / its peak (0 without a cut side)."""
    if span is None:
        return 0.0
    magnitude = np.sqrt(np.abs(mode.ex) ** 2 + np.abs(mode.ey) ** 2)
    rows = [np.take(magnitude, index, axis=axis) for axis, (_, _, cut_lo, cut_hi) in enumerate(span)
            for index, cut in ((0, cut_lo), (-1, cut_hi)) if cut]
    return max(float(np.max(row)) for row in rows) / float(np.max(magnitude))


def plane_coefficients(engine, normal_axis, cell, h_layer, origin=(0, 0), extents=None) -> dict:
    """Live coefficient planes of a one-sided TFSF plane (mode source, beam source: gaussian_beam3d), contiguous float32
    (n_u, n_v) in port order on the engine's device: 'cb_u' / 'cb_v' the E face cb of the two tangential components on
    cell layer `cell`, 'db' = (dt / mu) / (1 + sigma_m dt / (2 mu)) of the H edges on layer h_layer (their lower cell,
    kernels3d); over the transverse cells origin = (u0, v0) + extents = (n_u, n_v) (None: the whole grid plane)."""
    xp = engine.xp
    d = normal_axis
    u, v = port_axes(d)
    if extents is None:
        extents = (engine.shape[u], engine.shape[v])
    shape, start = [1, 1, 1], [0, 0, 0]
    start[d] = int(cell)
    shape[u], shape[v] = (int(count) for count in extents)
    start[u], start[v] = (int(first) for first in origin)
    coefficients = {}
    for key, axis in (('cb_u', u), ('cb_v', v)):
        box = xp.empty(shape, dtype=DTYPE)
        engine.face_cb_into(box, axis, start, shape)
        coefficients[key] = xp.ascontiguousarray(_plane(box, d, 0))
    ids = _plane(engine.material_id, d, h_layer)[start[u]:start[u] + shape[u], start[v]:start[v] + shape[v]]
    mu = engine.table_mu[ids] * DTYPE(MU0)
    loss = engine.table_sigma_m[ids] * DTYPE(0.5 * engine.dt) / mu
    coefficients['db'] = xp.ascontiguousarray(((DTYPE(engine.dt) / mu) / (DTYPE(1.0) + loss)).astype(DTYPE))
    return coefficients


def plane_pair_launch(fields, incident, coefficients, kind, normal_axis, label, origin=(0, 0)):
    """(grid, block, fixed args) of the _mode_port_pair_3d launch of the two corrections of `kind` ('h' / 'e') in
    `incident` [(component, layer, coefficient key, re, im)] (one layer; re / im / coefficient planes (n_u, n_v) in
    port order starting at the transverse cells origin = (u0, v0))."""
    pair = [entry for entry in incident if entry[0][0] == kind]
    layers = {layer for _, layer, _, _, _ in pair}
    if len(pair) != 2 or len(layers) != 1:
        raise ValueError(f'{label}: expected two {kind} corrections on one layer, got {len(pair)}')
    d = normal_axis
    u, v = port_axes(d)
    target = getattr(fields, pair[0][0])
    strides = tuple(int(stride) // target.itemsize for stride in target.strides)
    n_u, n_v = (int(count) for count in pair[0][3].shape)
    arrays = []
    for component, _, key, incident_re, incident_im in pair:
        arrays.append((getattr(fields, component), coefficients[key], incident_re, incident_im))
    (field_a, coef_a, re_a, im_a), (field_b, coef_b, re_b, im_b) = arrays
    base = layers.pop() * strides[d] + int(origin[0]) * strides[u] + int(origin[1]) * strides[v]
    args = (field_a, field_b, coef_a, coef_b, re_a, im_a, re_b, im_b, np.int64(base), np.int32(n_u), np.int32(n_v),
            np.int64(strides[u]), np.int64(strides[v]))
    return ((n_u * n_v + _PAIR_THREADS - 1) // _PAIR_THREADS,), (_PAIR_THREADS,), args


class ModeSource3D:
    """One-sided TFSF plane launching `power` [W] of mode `mode_number` along +-normal from cell layer `cell` (total
    field from it downstream); the interface face (scattered side) is the lo face of the cell ('positive') or its hi
    face. span (port_span): the mode of, and the launch over, those transverse cells only (None: the whole plane)."""

    def __init__(self, physics, normal_axis, cell, direction, mode_number, temporal, power, label, span=None):
        if direction not in MODE_DIRECTIONS:
            raise ValueError(f'{label} direction must be one of {MODE_DIRECTIONS}, got {direction!r}')
        if not hasattr(temporal, 'quadrature'):
            raise TypeError(f'{label} needs a gaussian or cw waveform (the complex profile needs the quadrature '
                            f'carrier), got {type(temporal).__name__}')
        if not float(power) > 0.0:
            raise ValueError(f'{label} power must be > 0 W, got {power!r}')
        self.physics = physics
        self.label = label
        self.normal_axis = int(normal_axis)
        self.cell = int(cell)
        self.direction = direction
        self.mode_number = _check_mode_number(mode_number)
        self.temporal = temporal
        self.power = float(power)
        self.span = span
        self._origin = (0, 0) if span is None else (span[0][0], span[1][0])
        self._extents = None if span is None else tuple(stop - start for start, stop, _, _ in span)
        self._sign = 1.0 if direction == 'positive' else -1.0
        self.h_layer = self.cell - 1 if direction == 'positive' else self.cell   # the interface face layer
        widths = physics.engine.widths[self.normal_axis]
        self.spacing = 0.5 * float(widths[self.h_layer] + widths[self.h_layer + 1])   # dual spacing at the interface
        self._omega = 2.0 * math.pi * float(temporal.f0)
        self.modes = None
        self.mode = None
        self.beta = None
        self.warnings = []
        self._incident = None       # [(component, layer, coefficient key, re, im)] device float32 planes
        self._curls = None          # host complex (n_u, n_v) incident curls (i_u, i_v) of the two E corrections
        self._turned = False        # the E planes hold the off-diagonal part of a crystal (_turn_electric)
        self._coefficients = {}     # key -> live db / cb plane (u, v), contiguous
        self._launches = {}         # kind 'h' / 'e' -> (fields, grid, block, fixed args) of its pair launch

    @property
    def solved(self) -> bool:
        return self.mode is not None

    def calibrate(self, engine):
        """Solve the mode until the first step (later material changes keep it), then refresh the live db / cb
        planes of the four corrections."""
        if self.mode is None or engine.n_step == 0:
            self._solve(engine)
        self._coefficients = plane_coefficients(engine, self.normal_axis, self.cell, self.h_layer, self._origin,
                                                self._extents)
        self._turn_electric(engine)
        self._launches = {}   # new coefficient planes (and incident planes after a solve): rebuilt at the next step

    def _solve(self, engine):
        d = self.normal_axis
        # E5: a re-solve (a later run's first step) starts from the last solve's modes (random share: missed modes)
        solve = solve_port_modes(self.physics, d, self.cell, self._omega, max(self.mode_number + 2, 4),
                                 start_vector=self.modes or None, warm_guard=bool(self.modes), span=self.span)
        if len(solve.modes) < self.mode_number:
            raise ValueError(f'{self.label}: the port plane has {len(solve.modes)} modes, mode_number '
                             f'{self.mode_number} does not exist (enlarge the plane or pick a lower mode)')
        mode = solve.modes[self.mode_number - 1]
        beta = discrete_beta(mode, self.spacing)
        flux_factor = math.cos(0.5 * self._omega * engine.dt) * math.cos(0.5 * beta.real * self.spacing)
        amplitude = math.sqrt(self.power / flux_factor)
        h_scale = self._sign * amplitude * cmath.exp(0.5j * beta * self.spacing)   # H one half spacing upstream
        e_u, e_v = amplitude * mode.ex, amplitude * mode.ey
        h_u, h_v = h_scale * mode.hx, h_scale * mode.hy
        widths = engine.widths[d]
        u, v = port_axes(d)
        inverse_h, inverse_e = 1.0 / self.spacing, 1.0 / float(widths[self.cell])
        sign = self._sign
        corrections = (('h' + AXES[u], self.h_layer, 'db', -sign * inverse_h * e_v),
                       ('h' + AXES[v], self.h_layer, 'db', sign * inverse_h * e_u),
                       ('e' + AXES[u], self.cell, 'cb_u', sign * inverse_e * h_v),
                       ('e' + AXES[v], self.cell, 'cb_v', -sign * inverse_e * h_u))
        self._incident = [(component, layer, key, *self._device_planes(engine, values))
                          for component, layer, key, values in corrections]
        self._curls = tuple(values for *_, values in corrections[2:])
        self.warnings = (list(solve.info.get('warnings', []))
                         + _mode_warnings(self.label, mode, self.mode_number, self.span)
                         + _quadrature_warnings(self.temporal, self.label))
        self.modes, self.mode, self.beta = solve.modes, mode, beta

    @staticmethod
    def _device_planes(engine, values):
        """(re, im) contiguous float32 device planes of a host complex plane."""
        xp = engine.xp
        return tuple(xp.ascontiguousarray(xp.asarray(part, dtype=DTYPE)) for part in (np.real(values), np.imag(values)))

    def _turn_electric(self, engine):
        """Fold the off-diagonal part of a turned crystal in the source layer into the two incident planes of the E
        corrections (module header) with the current cb and tensors; nothing without one."""
        coupling = layer_coupling(engine, self.normal_axis, self.cell, self.span)
        if coupling is None:
            if self._turned:   # materials changed: back to the plain curls
                self._incident[2:] = [(component, layer, key, *self._device_planes(engine, values))
                                      for (component, layer, key, *_), values in zip(self._incident[2:], self._curls)]
                self._turned = False
            return
        self._turned = True
        curl = np.concatenate([values.ravel() for values in self._curls])
        added = np.split(coupling[0] @ curl * (engine.dt / EPS0), 2)
        entries = []
        for (component, layer, key, *_), values, extra in zip(self._incident[2:], self._curls, added):
            cb = np.asarray(to_host(self._coefficients[key]), dtype=np.float64)
            extra = extra.reshape(cb.shape)
            folded = values + np.divide(extra, cb, out=np.zeros(cb.shape, dtype=np.complex128), where=cb > 0.0)
            entries.append((component, layer, key, *self._device_planes(engine, folded)))
        self._incident[2:] = entries

    def inject_magnetic(self, fields, t):
        """H corrections from the incident E at t (E^n time); nothing before the solve."""
        self._correct(fields, t, 'h')

    def inject(self, fields, t):
        """E corrections from the incident H at t (the E update centre)."""
        self._correct(fields, t, 'e')

    def _correct(self, fields, t, kind):
        """Both corrections of `kind` in one launch (fixed arguments cached per field set; fields rewritten in place)."""
        if self._incident is None:
            return
        launch = self._launches.get(kind)
        if launch is None or launch[0] is not fields:
            launch = self._launches[kind] = (fields, *self._pair_launch(fields, kind))
        _, grid, block, args = launch
        _mode_port_pair_3d(grid, block, (*args, DTYPE(self.temporal(t)), DTYPE(self.temporal.quadrature(t))))

    def _pair_launch(self, fields, kind):
        """(grid, block, fixed args) of the pair launch of `kind` (its two corrections share one layer)."""
        return plane_pair_launch(fields, self._incident, self._coefficients, kind, self.normal_axis, self.label,
                                 self._origin)

    def mode_table(self):
        """Rows per solved mode (MODE_TABLE_COLUMNS); ValueError before the solve."""
        if not self.solved:
            raise ValueError(_NOT_SOLVED)
        k0 = self._omega / C0
        rows = []
        for index, mode in enumerate(self.modes):
            beta = discrete_beta(mode, self.spacing)
            rows.append([index + 1, beta.real / k0, beta.imag / k0, -20.0 * beta.imag / math.log(10.0) / 100.0,
                         float(mode.te_fraction), float(mode.effective_area), float(mode.pml_fraction),
                         index + 1 == self.mode_number])
        return rows


class ModeMonitor3D:
    """Forward / backward amplitudes of mode `mode_number` on the cell-edge plane `edge` along normal_axis over the
    physical window (PlaneFlux3D spectra), or over the edge ranges `bounds` of a span (port_span, None: the whole
    plane); modes solved per frequency at finalize, followed outward by overlap."""

    def __init__(self, physics, normal_axis, edge, bounds, frequencies, mode_number, label, span=None):
        engine = physics.engine
        self.span = span
        self.physics = physics
        self.label = label
        self.feature_name = None   # name of its model feature (definition_sources3d; port_sweep3d finds it by that)
        self.normal_axis = int(normal_axis)
        self.edge = int(edge)
        self.mode_number = _check_mode_number(mode_number)
        self.plane = PlaneFlux3D(self.normal_axis, self.edge, bounds, frequencies, engine.dt, engine.widths,
                                 engine.shape, engine.periodic, xp=engine.xp,
                                 spectrum_precision=physics.spectrum_precision)
        self.frequencies = self.plane.frequencies
        self.dt = float(engine.dt)
        widths = engine.widths[self.normal_axis]
        self.spacing = 0.5 * float(widths[self.edge - 1] + widths[self.edge])
        self.modes = None
        self.betas = None
        self.test_modes = None   # biorthogonal test modes (the modes, or their -k_t partners under a Bloch phase)
        self.warnings = []

    @property
    def sample_interval(self):
        return self.plane.sample_interval

    @sample_interval.setter
    def sample_interval(self, value):
        self.plane.sample_interval = value

    @property
    def solved(self) -> bool:
        return self.modes is not None

    @property
    def spectrum_stores(self) -> tuple:
        return self.plane.spectrum_stores

    def update(self, fields, t):
        self.plane.update(fields, t)

    def calibrate(self, engine):
        """Solve the modes at every frequency until the first step (cell layer above the plane)."""
        if self.modes is None or engine.n_step == 0:
            self._solve()

    def _solve(self):
        omegas = 2.0 * np.pi * self.frequencies
        order = np.argsort(self.frequencies)
        position = self.frequencies.size // 2
        middle = order[position]
        n_modes = max(self.mode_number + 2, 4)
        selected = [None] * self.frequencies.size
        solve = solve_port_modes(self.physics, self.normal_axis, self.edge, omegas[middle], n_modes, span=self.span)
        if len(solve.modes) < self.mode_number:
            raise ValueError(f'{self.label}: the plane has {len(solve.modes)} modes, mode_number {self.mode_number} '
                             f'does not exist (enlarge the plane or pick a lower mode)')
        selected[middle] = solve.modes[self.mode_number - 1]
        warnings = list(solve.info.get('warnings', [])) + _mode_warnings(self.label, selected[middle],
                                                                          self.mode_number, self.span)
        doubtful = []
        for neighbours in (order[position + 1:], order[:position][::-1]):
            reference = selected[middle]
            for index in neighbours:
                candidates = solve_port_modes(self.physics, self.normal_axis, self.edge, omegas[index], n_modes,
                                              start_vector=reference, span=self.span).modes
                overlaps = [mode_overlap(reference, candidate) for candidate in candidates]
                if not overlaps:
                    raise ValueError(f'{self.label}: no mode found at {C0 / self.frequencies[index]:.4g} m')
                best = int(np.argmax(overlaps))
                if overlaps[best] < _TRACKING_WARN_OVERLAP:
                    doubtful.append(float(C0 / self.frequencies[index]))
                reference = selected[index] = candidates[best]
        if doubtful:
            warnings.append(f'{self.label}: following mode {self.mode_number} away from the centre wavelength is '
                            f'doubtful at {len(doubtful)} wavelength(s) ({min(doubtful):.4g}-{max(doubtful):.4g} m: '
                            f'overlap with the neighbouring wavelength below {_TRACKING_WARN_OVERLAP}); narrow the band')
        self.modes = selected
        self.betas = np.array([discrete_beta(mode, self.spacing) for mode in selected], dtype=np.complex128)
        # the unconjugated overlaps pair a +k_t field with the -k_t mode (a periodic product; biorthogonal for
        # reciprocal media): under a transverse Bloch phase every frequency solves its partner of equal beta
        self.test_modes = selected
        if port_boundary(self.physics.engine.config, self.normal_axis, self.span).has_bloch_phase:
            self.test_modes = [self._partner_mode(omega, mode, n_modes, warnings)
                               for omega, mode in zip(omegas, selected)]
        self.warnings = warnings

    def _partner_mode(self, omega, mode, n_modes, warnings):
        """The -k_t mode of equal beta (reciprocity) to `mode` at omega; a warning when the closest differs by more
        than _PARTNER_BETA_RTOL."""
        candidates = solve_port_modes(self.physics, self.normal_axis, self.edge, omega, n_modes,
                                      reverse_bloch=True, span=self.span).modes
        if not candidates:
            raise ValueError(f'{self.label}: no mode found at the opposite Bloch k (wavelength '
                             f'{2.0 * math.pi * C0 / omega:.4g} m)')
        mismatches = [abs(complex(candidate.beta) - complex(mode.beta)) / abs(complex(mode.beta))
                      for candidate in candidates]
        best = int(np.argmin(mismatches))
        if mismatches[best] > _PARTNER_BETA_RTOL:
            warnings.append(f'{self.label}: the -k_t partner of mode {self.mode_number} at '
                            f'{2.0 * math.pi * C0 / omega:.4g} m differs in beta by {mismatches[best]:.2g} (relative): '
                            'its amplitudes are approximate (non-reciprocal media or unresolved modes)')
        return candidates[best]

    def n_eff(self):
        """Complex128 (n_f,) beta_d / k0 of the followed mode; ValueError before the solve."""
        if not self.solved:
            raise ValueError(_NOT_SOLVED)
        return self.betas / (2.0 * np.pi * self.frequencies / C0)

    def power_factors(self):
        """(n_f,) flux-equivalent power (a.u., no 1/2) of a unit amplitude: 2 cos(omega dt/2) Re cos(beta_d D/2)."""
        return (2.0 * np.cos(np.pi * self.frequencies * self.dt)
                * np.real(np.cos(0.5 * self.betas * self.spacing)))

    def amplitudes(self):
        """(a_positive, a_negative) complex128 (n_f,) in units of the solver-normalised mode (one transfer per
        spectrum): a = (X / (c N_X) +- Y / N_Y) / 2, X = int E x H_t, Y = int E_t x H, N_X = int E_m x H_t, N_Y = int
        E_t x H_m (unconjugated; test mode t = the mode itself, or its -k_t partner under a transverse Bloch phase)."""
        if not self.solved:
            raise ValueError(_NOT_SOLVED)
        pairs = self.plane.host_pairs()
        positive = np.empty(self.frequencies.size, dtype=np.complex128)
        negative = np.empty(self.frequencies.size, dtype=np.complex128)
        for index, (mode, test, beta) in enumerate(zip(self.modes, self.test_modes, self.betas)):
            cross_field, cross_mode, norm_field, norm_mode = 0j, 0j, 0j, 0j
            for pair, e_spectrum, h_spectrum in pairs:
                mode_e, mode_h = self._mode_samples(mode, pair)
                test_e, test_h = (mode_e, mode_h) if test is mode else self._mode_samples(test, pair)
                weights = pair['sign'] * pair['area']
                cross_field += np.sum(e_spectrum[index] * test_h * weights)
                cross_mode += np.sum(test_e * h_spectrum[index] * weights)
                norm_field += np.sum(mode_e * test_h * weights)
                norm_mode += np.sum(test_e * mode_h * weights)
            centre_to_plane = cmath.cos(0.5 * beta * self.spacing)
            from_e, from_h = cross_field / (centre_to_plane * norm_field), cross_mode / norm_mode
            positive[index] = 0.5 * (from_e + from_h)
            negative[index] = 0.5 * (from_e - from_h)
        return positive, negative

    def _mode_samples(self, mode, pair):
        """Mode E / H of a PlaneFlux3D pair restricted to its samples, in the pair's grid axis order."""
        u, v = port_axes(self.normal_axis)
        local = {u: ('ex', 'hx'), v: ('ey', 'hy')}
        rows = {pair['face_axis']: pair['face_slice'], pair['cell_axis']: pair['cell_slice']}
        if self.span is not None:   # grid cells -> the span's own cells
            rows = {axis: slice(rows[axis].start - start, rows[axis].stop - start)
                    for axis, (start, _, _, _) in zip((u, v), self.span)}
        samples = []
        for name in (local[pair['e_axis']][0], local[pair['h_axis']][1]):
            values = getattr(mode, name)[rows[u], rows[v]]
            samples.append(values if u < v else values.T)
        return samples


# ---- results ----
def mode_source_result_3d(source) -> dict:
    """'table' of the modes solved at the source wavelength (MODE_TABLE_COLUMNS); ValueError before the solve."""
    return {'kind': 'table', 'columns': list(MODE_TABLE_COLUMNS), 'units': list(MODE_TABLE_UNITS),
            'rows': [list(row) for row in source.mode_table()], 'wavelength': float(C0 / source.temporal.f0),
            'power': source.power, 'direction': source.direction, 'mode_number': source.mode_number}


def mode_monitor_result_3d(monitor, physics) -> dict:
    """'xy' vs wavelength: power_* a.u. (flux-plane convention), power_per_cw_* [W] with a shared waveform, fraction_*
    = mode power / source power with exactly one ModeSource3D (NaN where its spectrum is too weak)."""
    frequency = np.array(monitor.frequencies, dtype=np.float64)
    wavelength = C0 / frequency
    factors = monitor.power_factors()
    amplitudes = dict(zip(MODE_DIRECTIONS, monitor.amplitudes()))
    series = {f'power_{direction}': factors * np.abs(amplitude) ** 2 for direction, amplitude in amplitudes.items()}
    series_units = dict.fromkeys(series, 'a.u.')
    shared = shared_waveform_spectrum(physics, frequency, monitor.sample_interval)
    if shared is not None:
        for direction in MODE_DIRECTIONS:
            series[f'power_per_cw_{direction}'] = _per_cw(series[f'power_{direction}'], *shared, factor=2.0)
            series_units[f'power_per_cw_{direction}'] = 'W'
    sources = [source for source in physics.sources if isinstance(source, ModeSource3D)]
    normalized = len(sources) == 1
    if normalized:
        spectrum, valid = _normalizing_spectrum(sources[0], physics, frequency, monitor.sample_interval)
        for direction in MODE_DIRECTIONS:
            per_cw = _per_cw(series[f'power_{direction}'], spectrum, valid, factor=2.0)
            series[f'fraction_{direction}'] = per_cw / sources[0].power
            series_units[f'fraction_{direction}'] = '1'
    n_eff = monitor.n_eff()
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Mode power',
            'series': series, 'series_units': series_units, 'frequency': frequency, 'wavelength': wavelength.copy(),
            'n_eff': n_eff.real.copy(), 'n_eff_imag': n_eff.imag.copy(), 'mode_number': monitor.mode_number,
            'normalized': normalized}
