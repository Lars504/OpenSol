"""Finite-volume scalar diffusion on the physical window: -div(c grad u) = s with Dirichlet / Neumann / Robin outer
faces, fixed cells eliminated, Jacobi-PCG (solvers.pcg). Shared by heat (c = k, u = T - T0) and the potential physics
(c = sigma or eps0 eps_dc, u = V). Units: conductances [c], rhs and fluxes [c u], sources [c u / m^2] times the cell
area (3D: the 7-point operator of fv_diffusion_3d, sources [c u / m^3] times the cell volume). 2D face areas, widths and
cell areas come from the window's core.metric.WindowMetric ((x, y), (r, z), (r, phi) or (r, theta)); a phi wrap
(WindowMetric.wrap_sign) joins the y_hi face of the last angle cells to the y_lo face of the first ones; an (r, z)
azimuthal order m != 0 (symmetry 2.14) solves the amplitude u_m of u_m(r, z) cos(m phi): + c_xx m^2 / r_c^2 x volume on
the diagonal, rings weighted by pi.
Array-module agnostic: the Domain's backend (cupy / cupyx on the gpu, numpy / scipy on the cpu)."""
from dataclasses import replace

import numpy as np

from ..solvers.pcg import DTYPE_PRECISIONS, SOLVER_DTYPE_NAMES, PCGSolver
from .backend import array_module_of, cp, host_copy, ndimage_module, sparse_module, to_host, write_host_into
from .box_values import BoxValues
from .constants import DTYPE, FACES, FACES_3D
from .error_indicators import compliance, face_jump_indicator
from .fv_diffusion_3d import (FACE_AXIS_3D, FaceGeometry, anchor_link_graph, assembled_operator,
                              boundary_half_cell_conductance, build_laplacian, crossing_outflow,
                              edge_extension_views_3d, face_cells, face_lower_shares, flux_at_centres,
                              off_diagonal_product)
from .fv_diffusion_fused import (face_parameters, geometry_factors, launch_shape, positive_pattern_moved,
                                 reassemble_elimination, reassemble_entries)
from .kernels import axis_first_reduce, twin
from .metric import GRIDS, Separable, face_positions, ring_angle, window_metric, window_metric_3d
from .monitors import FieldProbe
from .solver_base import ONE_LONG_STEP, PhysicsSolver

# gpu PCGSolver preconditioners whose CG check blocks are replayed as CUDA graphs (pcg factorize capture_blocks): a
# Jacobi block is 16 iterations of ~6 launches, launch-bound below ~1e5 cells. Every array a block reads (A_solve data,
# inverse_diagonal, the solution vector) is replaced only together with a new factorize, which drops the graphs.
# 'multigrid': a block of 2 iterations with its V-cycles (their kernels launched into the block's capture instead of
# their own graph; the hierarchy is rebuilt only by factorize too).
CAPTURED_PRECONDITIONERS = ('jacobi', 'multigrid')
# re-assemblies on the kept 5 / 7-point pattern (no phi wrap, c_xy term or cut cells) run the two fused kernels of
# core.fv_diffusion_fused instead of ~25 launches (False: always the build_laplacian path)
FUSED_REASSEMBLY = True


class BCSide:
    """Outer-face condition: dirichlet (value required = the unknown at the face), neumann (value = inward flux
    [c u / m], default 0 = insulated) or robin (h [c / m] >= 0 and external both required). Other arguments raise.
    conductance_factor (> 0, dirichlet / robin) scales the face's half-cell conductance 2 c / w (magnetic axis: 2)."""

    __slots__ = ("kind", "value", "h", "external", "conductance_factor")

    # Arguments each kind accepts and the ones it requires.
    _KIND_ARGUMENTS = {'dirichlet': (('value', 'conductance_factor'), ('value',)),
                       'neumann': (('value',), ()),
                       'robin': (('h', 'external', 'conductance_factor'), ('h', 'external'))}

    def __init__(self, kind: str = "neumann", value: float = None,
                 h: float = None, external: float = None, conductance_factor: float = None):
        if kind not in self._KIND_ARGUMENTS:
            raise ValueError(f"unknown BC kind '{kind}'")
        given = {name: number for name, number in (('value', value), ('h', h), ('external', external),
                                                   ('conductance_factor', conductance_factor))
                 if number is not None}
        accepted, required = self._KIND_ARGUMENTS[kind]
        irrelevant = sorted(set(given) - set(accepted))
        if irrelevant:
            raise ValueError(f"BCSide('{kind}') does not take {', '.join(irrelevant)} "
                             f"(accepts {', '.join(accepted)})")
        missing = [name for name in required if name not in given]
        if missing:
            raise ValueError(f"BCSide('{kind}') requires {', '.join(missing)}")
        for name, number in given.items():
            if not np.isfinite(float(number)):
                raise ValueError(f"BCSide {name} must be finite, got {number}")
        if given.get('h', 0.0) < 0.0:
            raise ValueError(f"transfer coefficient h must be >= 0, got {h}")
        if given.get('conductance_factor', 1.0) <= 0.0:
            raise ValueError(f"conductance_factor must be > 0, got {conductance_factor}")
        self.kind = kind
        self.value = float(given.get('value', 0.0))   # unused slots stay 0.0
        self.h = float(given.get('h', 0.0))
        self.external = float(given.get('external', 0.0))
        self.conductance_factor = float(given.get('conductance_factor', 1.0))


class ScalarBoundaryConfig:
    """One BCSide per outer window face; unset faces are insulated (zero-flux neumann); z_lo / z_hi act only on a 3D
    domain."""

    def __init__(self,
                 x_lo: BCSide = None, x_hi: BCSide = None,
                 y_lo: BCSide = None, y_hi: BCSide = None,
                 z_lo: BCSide = None, z_hi: BCSide = None):
        given = {'x_lo': x_lo, 'x_hi': x_hi, 'y_lo': y_lo, 'y_hi': y_hi, 'z_lo': z_lo, 'z_hi': z_hi}
        for face in FACES_3D:
            setattr(self, face, given[face] if given[face] is not None else BCSide("neumann"))

    def sides(self):
        return {face: getattr(self, face) for face in FACES}


class CrossQuads:
    """c_xy cross term of one 2D Cartesian assembly per interior vertex (the quad of its four cells, (nx-1, ny-1)):
    area-weighted mean c_xy (0 off `conducting`), lower cells' width shares and centre spacings [m] along x / y."""

    __slots__ = ('coefficient', 'conducting', 'lower_x', 'lower_y', 'spacing_x', 'spacing_y')

    def __init__(self, coefficient, conducting, lower_x, lower_y, spacing_x, spacing_y):
        self.coefficient = coefficient   # (nx-1, ny-1) [c]
        self.conducting = conducting     # (nx-1, ny-1) bool: all four cells conduct (c_xx, c_yy > 0) or are held
        self.lower_x = lower_x           # (nx-1, 1) lower-x cell's share of the centre spacing
        self.lower_y = lower_y           # (1, ny-1)
        self.spacing_x = spacing_x       # (nx-1, 1) centre spacing [m]
        self.spacing_y = spacing_y       # (1, ny-1)

    def mean_differences(self, unknown):
        """(mean x difference, mean y difference) of a window-shaped unknown per quad: its exact linear-u steps."""
        mean_dx = 0.5 * ((unknown[1:, :-1] - unknown[:-1, :-1]) + (unknown[1:, 1:] - unknown[:-1, 1:]))
        mean_dy = 0.5 * ((unknown[:-1, 1:] - unknown[:-1, :-1]) + (unknown[1:, 1:] - unknown[1:, :-1]))
        return mean_dx, mean_dy


# Quad corners as window slices (SW, SE, NW, NE) and each corner cell's share of the quad's area.
_QUAD_CORNERS = ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(None, -1)),
                 (slice(None, -1), slice(1, None)), (slice(1, None), slice(1, None)))


def _quad_corner_shares(cross):
    return (cross.lower_x * cross.lower_y, (1.0 - cross.lower_x) * cross.lower_y,
            cross.lower_x * (1.0 - cross.lower_y), (1.0 - cross.lower_x) * (1.0 - cross.lower_y))


def cross_quads(c_xx, c_yy, c_xy, dx_cells, dy_cells, dtype, held=None):
    """CrossQuads of window coefficient arrays (host widths dx_cells / dy_cells, held a bool window mask or None)."""
    xp = array_module_of(c_xx)
    dx_host = np.asarray(dx_cells, dtype=np.float64)
    dy_host = np.asarray(dy_cells, dtype=np.float64)
    c_xy = xp.asarray(c_xy, dtype=dtype)
    conducting = (c_xx > 0) & (c_yy > 0)
    if held is not None:
        conducting = conducting | held
    quad_conducting = conducting[:-1, :-1] & conducting[1:, 1:] & conducting[:-1, 1:] & conducting[1:, :-1]
    lower_x = xp.asarray(dx_host[:-1] / (dx_host[:-1] + dx_host[1:]), dtype=dtype)[:, None]   # lower cell's share
    lower_y = xp.asarray(dy_host[:-1] / (dy_host[:-1] + dy_host[1:]), dtype=dtype)[None, :]
    quad_mean = (lower_x * (lower_y * c_xy[:-1, :-1] + (1.0 - lower_y) * c_xy[:-1, 1:])
                 + (1.0 - lower_x) * (lower_y * c_xy[1:, :-1] + (1.0 - lower_y) * c_xy[1:, 1:]))
    spacing_x = xp.asarray(0.5 * (dx_host[:-1] + dx_host[1:]), dtype=dtype)[:, None]
    spacing_y = xp.asarray(0.5 * (dy_host[:-1] + dy_host[1:]), dtype=dtype)[None, :]
    return CrossQuads(xp.where(quad_conducting, quad_mean, 0.0), quad_conducting, lower_x, lower_y,
                      spacing_x, spacing_y)


def build_anisotropic_laplacian(c_xx, c_yy, c_xy, dx_cells, dy_cells, bcs,
                                pattern=None, dtype=np.float32, reference=0.0, held=None, metric=None, held_wall=None,
                                apertures=None, kxy_active=None, cross=None, geometry=None):
    """2D FV diffusion operator (fv_diffusion_3d.build_laplacian): A [c], boundary rhs [c u], pattern, interior
    (conductance_x, conductance_y), {face: boundary_face_terms} and the phi-wrap conductance (nx,) (None without a
    wrap) for u - reference; c window-shaped (nx, ny) backend arrays (c_xx's module sets the backend: cupyx or scipy
    CSR), host widths, held / held_wall (cut cells: (t_x, t_y) face fractions) as fv_diffusion_3d.face_conductances;
    apertures = (a_x (nx-1, ny), a_y (nx, ny-1)) backend arrays scale the interior face areas (cut cells at insulated
    walls, core.cut_cells).
    metric: the window's core.metric.WindowMetric (None = (x, y) of the widths): its face areas and physical widths
    make A and rhs totals per metre of depth (planar) or per whole ring (axisymmetric, [c u m]); with its wrap_sign s
    the wrap pair couples the last and first angle cells by -s g (y_lo / y_hi then take no condition: insulated only).
    geometry: the caller's FaceGeometry of that metric in dtype (None = built here).
    kxy_active: the caller's decision whether c_xy is nonzero (None = test it here, one host sync); cross: the caller's
    cross_quads of these coefficients (None = built here when kxy_active). Cross term 2 c_xy d2u/dxdy per interior
    vertex: quad energy c_q/2 [(u_NE - u_SW)^2 - (u_NW - u_SE)^2] = 2 c_q (mean x difference) (mean y difference),
    the exact cross energy of a linear u over the rectangle between the four centres on any widths; c_q = the
    area-weighted mean c_xy of that rectangle (0 unless all four conduct or are held); no cross flux through outer
    faces; for uniform c_xy the interior stencil is NE/SW pairs -c_xy/2, NW/SE pairs +c_xy/2 with no diagonal."""
    xp = array_module_of(c_xx)
    nx, ny = c_xx.shape
    dx_host = np.asarray(dx_cells, dtype=np.float64)
    dy_host = np.asarray(dy_cells, dtype=np.float64)
    if dx_host.shape != (nx,) or dy_host.shape != (ny,):
        raise ValueError(
            f"cell widths {dx_host.shape}, {dy_host.shape} do not match coefficient arrays {c_xx.shape}")
    if metric is None:
        metric = window_metric(dx_host, dy_host)
    elif metric.volume.along_x.shape != (nx,) or metric.volume.along_y.shape != (ny,):
        raise ValueError(f"metric of {metric.volume.along_x.size} x {metric.volume.along_y.size} cells does not "
                         f"match coefficient arrays {c_xx.shape}")

    c_xx = xp.asarray(c_xx, dtype=dtype)
    c_yy = xp.asarray(c_yy, dtype=dtype)

    if kxy_active is None:
        kxy_active = bool(array_module_of(c_xy).any(c_xy))
    if kxy_active and not metric.cartesian_planar:
        raise NotImplementedError(f"c_xy cross conduction is not available on the {metric.label()} grid: set the "
                                  "xy component to 0.")
    if metric.wrap_sign:
        if ny < 3:
            raise ValueError(f"a phi wrap needs at least 3 angle cells, got {ny}")
        for face in ('y_lo', 'y_hi'):
            bc = getattr(bcs, face)
            if bc.kind != 'neumann' or bc.value != 0.0:
                raise ValueError(f"{face} of a polar window with angle_wrap {metric.coordinates.angle_wrap!r} is joined "
                                 f"to the opposite face (phi wrap) and takes no boundary condition, got {bc.kind} "
                                 f"(value {bc.value:g})")
    if geometry is None:
        geometry = FaceGeometry(metric, dtype, xp)
    if kxy_active and cross is None:
        cross = cross_quads(c_xx, c_yy, c_xy, dx_host, dy_host, dtype, held)
    return build_laplacian((c_xx, c_yy), geometry, bcs, pattern=pattern, dtype=dtype, reference=reference, held=held,
                           held_wall=held_wall, apertures=apertures, cross=cross if kxy_active else None)


def edge_extension_views(array, x_range, y_range):
    """(destination, source) view pairs copying the outermost window row/column of a full-grid 2D array into the PML
    ring (fv_diffusion_3d.edge_extension_views_3d on the window slices)."""
    return edge_extension_views_3d(array, (slice(*x_range), slice(*y_range)))


def _source_rhs_host(coupled_source, applied_source, cell_area, free_mask, rhs_offset, rhs_drive, rhs, rhs_full):
    """numpy twin of _source_rhs."""
    source = (np.asarray(coupled_source, dtype=rhs.dtype) + np.asarray(applied_source, dtype=rhs.dtype)) * cell_area
    np.add(free_mask * source, rhs_offset, out=rhs)
    np.add(source, rhs_drive, out=rhs_full)


def _source_rhs_capacity_host(coupled_source, applied_source, cell_area, free_mask, rhs_offset, rhs_drive,
                              capacity_over_dt, unknown_old, rhs, rhs_full, source):
    """numpy twin of _source_rhs_capacity."""
    np.multiply(np.asarray(coupled_source, dtype=rhs.dtype) + np.asarray(applied_source, dtype=rhs.dtype), cell_area,
                out=source)
    capacity = capacity_over_dt * unknown_old
    np.add(free_mask * (source + capacity), rhs_offset, out=rhs)
    np.add(source + rhs_drive, capacity, out=rhs_full)


def _eliminate_fixed_entries_host(data, row, column, free, solve_data):
    """numpy twin of _eliminate_fixed_entries (solve_data may be data: in place); one entry-sized gather at a time."""
    np.multiply(data, free[row], out=solve_data)
    solve_data *= free[column]


def _anchor_code_host(c_xx, c_yy, c_zz, held, fixed, loss, capacity, code):
    """numpy twin of _anchor_code (c_zz / capacity may be scalars)."""
    code[...] = 0
    for bit, flag in enumerate((c_xx > 0, c_yy > 0, np.asarray(c_zz) > 0, held, fixed, loss,
                                np.asarray(capacity) > 0)):
        code |= np.asarray(flag, dtype=np.uint8) << np.uint8(bit)


# Eliminated rhs (solved) and un-eliminated rhs (flux accounting) of a steady solve, one fused pass.
_source_rhs = twin('core.fv_source_rhs', cp.ElementwiseKernel(
    'float32 coupled_source, float32 applied_source, T cell_area, T free_mask, T rhs_offset, T rhs_drive',
    'T rhs, T rhs_full',
    'rhs = free_mask * ((T)coupled_source + (T)applied_source) * cell_area + rhs_offset;'
    'rhs_full = ((T)coupled_source + (T)applied_source) * cell_area + rhs_drive;',
    'fv_source_rhs'), _source_rhs_host)

# Same with the implicit-Euler capacity term C/dt * u_old; also writes the source [c u] the step used (the balance
# check: the owner's source arrays may change after the step).
_source_rhs_capacity = twin('core.fv_source_rhs_capacity', cp.ElementwiseKernel(
    'float32 coupled_source, float32 applied_source, T cell_area, T free_mask, T rhs_offset, T rhs_drive, '
    'T capacity_over_dt, T unknown_old',
    'T rhs, T rhs_full, T source',
    'source = ((T)coupled_source + (T)applied_source) * cell_area;'
    'rhs = free_mask * (source + capacity_over_dt * unknown_old) + rhs_offset;'
    'rhs_full = source + rhs_drive + capacity_over_dt * unknown_old;',
    'fv_source_rhs_capacity'), _source_rhs_capacity_host)

# A_solve values of the fixed-cell elimination: entry x free(row) x free(column), one pass over the CSR entries; each
# entry reads only itself, so solve_data may be the data array (DiffusionSystem.assemble eliminates in place).
_eliminate_fixed_entries = twin('core.fv_eliminate_fixed_entries', cp.ElementwiseKernel(
    'T data, I row, I column, raw T free', 'T solve_data',
    'solve_data = data * free[row] * free[column]',
    'fv_eliminate_fixed_entries'), _eliminate_fixed_entries_host)

# Per-cell code of what the anchor check reads (bits 0-6: c_xx, c_yy, c_zz > 0, held, fixed, loss anchor, capacity >
# 0; bit 7, an outer face with conductance > 0, is added by the caller): an unchanged code skips the labelling.
_anchor_code = twin('core.fv_anchor_code', cp.ElementwiseKernel(
    'T c_xx, T c_yy, T c_zz, bool held, bool fixed, bool loss, T capacity', 'uint8 code',
    'code = (unsigned char)((c_xx > 0) | ((c_yy > 0) << 1) | ((c_zz > 0) << 2) | (held << 3) | (fixed << 4)'
    ' | (loss << 5) | ((capacity > 0) << 6))',
    'fv_anchor_code'), _anchor_code_host)


def _join_wrapped_regions(labels_last, labels_first, wrap_links, anchored, wrap_sign):
    """(regions, floating regions) of the link-graph labels (host; anchored indexed by label, 0 = none) joined across
    the conducting phi-wrap links: a union-find with sign parity, where a wrap closing a loop with u = -u (antiperiodic)
    anchors its region."""
    parent = np.arange(anchored.size)
    parity = np.zeros(anchored.size, dtype=np.int8)   # sign of a label relative to its parent (1 = flipped)
    size = np.ones(anchored.size, dtype=np.int64)
    anchored = np.array(anchored, dtype=bool)
    flip = 1 if wrap_sign < 0 else 0   # the wrap link asks u_last = wrap_sign u_first

    def find(label):
        relative = 0
        while parent[label] != label:
            relative ^= int(parity[label])
            label = parent[label]
        return label, relative

    for last, first in zip(np.asarray(labels_last)[wrap_links], np.asarray(labels_first)[wrap_links]):
        root_last, parity_last = find(int(last))
        root_first, parity_first = find(int(first))
        if root_last == root_first:
            if parity_last ^ parity_first != flip:
                anchored[root_last] = True   # an odd loop: only u = 0 satisfies it
            continue
        if size[root_last] < size[root_first]:
            root_last, root_first = root_first, root_last
            parity_last, parity_first = parity_first, parity_last
        parent[root_first] = root_last
        parity[root_first] = parity_last ^ parity_first ^ flip
        size[root_last] += size[root_first]
        anchored[root_last] |= anchored[root_first]
    roots = [label for label in range(1, anchored.size) if parent[label] == label]
    return len(roots), sum(1 for root in roots if not anchored[root])


def host_copies(arrays) -> dict:
    """{name: host copy} of a {name: numpy / cupy array} dict (snapshot solutions: core.backend.host_copy)."""
    return {name: host_copy(array) for name, array in arrays.items()}


def write_host_copies(targets, copies) -> None:
    """Write host_copies(...) back in place into the {name: array} targets (KeyError for a name they lack)."""
    for name, values in copies.items():
        write_host_into(targets[name], values)


class FieldSnapshots:
    """Mixin: solution_state / restore_solution (solver_hooks.SolutionStateSolver) of a solver whose snapshot is the
    host copies of the arrays its renderer reads, _solution_arrays() and with materials _material_arrays() ({name:
    array} each, written back in place); its system and loop state are never read, so they stay the live ones."""

    def solution_state(self, materials=False) -> dict:
        state = {'fields': host_copies(self._solution_arrays())}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back in place (an array allocated after the state was taken keeps its live values)."""
        write_host_copies(self._solution_arrays(), state['fields'])
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])


def _forwarded(owner_attribute, name, cast=None, check=None, doc=None):
    """Property reading `name` of self.<owner_attribute>; with cast also a setter (check(value) first, then the cast
    value written there)."""
    def getter(self):
        return getattr(getattr(self, owner_attribute), name)
    if cast is None:
        return property(getter, doc=doc)

    def setter(self, value):
        if check is not None:
            check(value)
        setattr(getattr(self, owner_attribute), name, cast(value))
    return property(getter, setter, doc=doc)


def _require_positive_tolerance(value):
    if not value > 0.0:
        raise ValueError(f"need tol > 0, got {value}")


def _require_iteration_limit(value):
    if int(value) < 1:
        raise ValueError(f"need max_iter >= 1, got {value}")


# last-solve record of a linear solver (PCGSolver, the exact solvers' ExactSolveRecord): what extra solves on a kept
# operator overwrite and solve_record / restore_solve_record put back; cumulative work counters are not part of it
SOLVE_RECORD = ('last_iters', 'last_converged', 'last_residual', 'last_warning')


def solve_record(linear_solver) -> tuple:
    """The SOLVE_RECORD attributes of a linear solver (restore_solve_record writes them back)."""
    return tuple(getattr(linear_solver, name) for name in SOLVE_RECORD)


def restore_solve_record(linear_solver, record) -> None:
    for name, value in zip(SOLVE_RECORD, record):
        setattr(linear_solver, name, value)


class DiffusionSystem:
    """Window system of one FV diffusion unknown: buffers, fixed-cell elimination, anchor check, the Jacobi-PCG solve
    (`linear_solver`, a solvers.pcg.PCGSolver holding the convergence record) and the flux / dissipation
    post-processing; the owning physics calls prepare(domain) first and supplies coefficients, sources and BCs."""

    def __init__(self, domain, precision, tol, max_iter, label, unknown_name, anchor_text, remedy_text,
                 compute_residual=False, axisymmetric=False, linear_solver=None, azimuthal_order=0):
        from ..solvers.diffusion_direct import DiffusionDirectSolver
        from ..solvers.sparse_direct import SparseDirectSolver
        if isinstance(linear_solver, SparseDirectSolver):   # a sparse_direct node / the 2D cpu Automatic: direct solves
            linear_solver = DiffusionDirectSolver(linear_solver)
        if linear_solver is not None:   # the build's 'linear' solver (ctx.solvers): its precision, tol and limit win
            precision = SOLVER_DTYPE_NAMES[linear_solver.precision]
        if precision not in DTYPE_PRECISIONS:
            raise ValueError(f"precision must be 'float32' or 'float64', got {precision!r}")
        if not callable(label):
            raise TypeError(f"label must be a zero-argument callable returning the message prefix, "
                            f"got {type(label).__name__}")
        if isinstance(azimuthal_order, bool) or int(azimuthal_order) != azimuthal_order or azimuthal_order < 0:
            raise ValueError(f"{label()}: azimuthal_order must be an integer >= 0, got {azimuthal_order!r}")
        if azimuthal_order and not axisymmetric:
            raise ValueError(f"{label()}: azimuthal_order {azimuthal_order} needs the axisymmetric (r, z) geometry")
        self.domain = domain
        self.backend = domain.backend.name   # 'gpu' (cupy / cupyx) or 'cpu' (numpy / scipy)
        self.xp = domain.backend.xp
        self.precision = precision
        self.dtype = np.float64 if precision == 'float64' else np.float32
        # whole rings: (r, z) about the window's x_lo edge, or (r, theta) about theta = 0 on a polar domain
        self.axisymmetric = bool(axisymmetric)
        # symmetry 2.14: (r, z) order m of u = u_m(r, z) cos(m phi); m != 0 adds c_xx m^2 / r_c^2 per volume, rings pi
        self.azimuthal_order = int(azimuthal_order)
        self.metric = None   # core.metric.WindowMetric of the window (2D), set by prepare
        self.metric_3d = None   # core.metric.WindowMetric3D of a 3D window ((x, y, z) or (r, phi, z)), set by prepare
        # per axis None or (lower, upper) host half-cell length ratios (set_half_cell_ratios: an owner opt-in, reset by
        # prepare); None: every half cell is L / 2 (all other owners)
        self._half_ratios = None
        self._stretched = False   # set_coordinate_stretch ran since the last prepare
        self.label = label                # () -> e.g. "heat 'heat'" (the runner names the physics after construction)
        self.unknown_name = unknown_name
        self.anchor_text = anchor_text
        self.remedy_text = remedy_text
        # raises for tol <= 0 / max_iter < 1; factorized at every assemble
        if linear_solver is None:
            linear_solver = PCGSolver(DTYPE_PRECISIONS[precision], float(tol), int(max_iter), label=label,
                                      backend=self.backend)
        if getattr(linear_solver, 'backend', self.backend) != self.backend:
            raise ValueError(f"{label()}: the linear solver runs on the {linear_solver.backend} backend, the domain on "
                             f"the {self.backend} one")
        linear_solver.label = label         # messages name the physics
        linear_solver.compute_residual = bool(compute_residual)
        self.linear_solver = linear_solver
        # A_solve is symmetric by construction (both entries of a face from one conductance array, c_xy / wrap pairs
        # alike, a symmetric elimination): a direct factor (bare or inside magnetic's KeptPreconditionerSolver) skips
        # cuDSS's device symmetry check and its transpose map
        direct = getattr(linear_solver, 'inner', linear_solver)
        if isinstance(direct, DiffusionDirectSolver):
            direct.symmetric_known = True
        self.require_anchors = True         # False: no singular-system check (the heat noise solve adds j omega C)
        self.n_diagonal_refreshes = 0       # refresh_diagonal calls that replaced a full assembly
        self.n_held_refreshes = 0           # refresh_held_values calls that replaced a full assembly
        self.fused_reassembly = FUSED_REASSEMBLY   # False: every assembly through build_laplacian (parity tests)
        self.n_fused_assemblies = 0         # assemblies by the fused kernels (core.fv_diffusion_fused)
        self.n_anchor_shortcuts = 0         # anchor checks reduced to the c > 0 pattern test (coefficient-only change)
        self._assembled_held_count = None   # count of fixed_user cells at the last assembly (0-d device / int)
        self.n_assemblies = 0               # full assemblies (_keep_assembly)
        self.operator_revision = 0          # assemblies + in-place refreshes: which operator a solution_state belongs to
        # owner hook (DiffusionPhysicsBase): called with new / old volume fractions (window device array) whenever the
        # insulated-wall cut cells change cell_area, so perimeter flux densities keep their totals
        self.volume_fraction_listener = None
        self.operator_dirty = True

    @property
    def operator_dirty(self) -> bool:
        """True when the last assembly is stale; setting it (either way) also clears the diagonal-only mark."""
        return self._operator_dirty

    @operator_dirty.setter
    def operator_dirty(self, value: bool) -> None:
        self._operator_dirty = bool(value)
        self._diagonal_only_change = False   # True only while the losses alone changed since the last assembly
        self._held_values_only_change = False   # True only while set_fixed alone ran since the last assembly
        self._coefficients_only_change = False   # True only while coefficient values alone changed since then

    def _mark_diagonal_changed(self) -> None:
        """operator_dirty after a loss change; keeps refresh_diagonal possible when nothing else changed."""
        diagonal_only = (not self._operator_dirty or self._diagonal_only_change) and self.assembled
        self.operator_dirty = True
        self._diagonal_only_change = diagonal_only

    def mark_coefficients_changed(self) -> None:
        """operator_dirty after a change of coefficient values alone (the owner's materials_changed: k(T), sigma(T));
        the next assembly checks anchors only when a c > 0 (or C/dt > 0) pattern moved, unless anything else dirtied
        the operator since (every other setter clears the mark)."""
        coefficients_only = ((not self._operator_dirty or self._coefficients_only_change)
                             and self.assembled)
        self.operator_dirty = True
        self._coefficients_only_change = coefficients_only

    @property
    def ring_angle(self) -> float:
        """Angle weight [rad] of the axisymmetric rings (core.metric.ring_angle: 2 pi, pi at an order m != 0)."""
        return ring_angle(self.azimuthal_order)

    def _azimuthal_diagonal(self, c_xx):
        """c_xx m^2 / r_c^2 x cell volume [c] (window, solve dtype) of an order m != 0, 0 on held cells (ideal: their
        own azimuthal exchange is internal); None at m = 0."""
        if self._azimuthal_factor is None:
            return None
        xp = self.xp
        diagonal = xp.asarray(c_xx, dtype=self.dtype) * self._azimuthal_factor * self.cell_area
        return xp.where(self.fixed_user, 0.0, diagonal).astype(self.dtype, copy=False)

    # --- solver settings and convergence record (the PCGSolver holds them) ------

    tol = _forwarded('linear_solver', 'tolerance', float)
    max_iter = _forwarded('linear_solver', 'max_iterations', int)
    compute_residual = _forwarded('linear_solver', 'compute_residual', bool)
    n_solves = _forwarded('linear_solver', 'n_solves')
    last_iters = _forwarded('linear_solver', 'last_iters')
    last_converged = _forwarded('linear_solver', 'last_converged')
    last_residual = _forwarded('linear_solver', 'last_residual', doc=(
        "||b - A x|| relative to the last solve's stop reference (see solve); nan unless compute_residual or "
        "unconverged."))
    last_warning = _forwarded('linear_solver', 'last_warning')
    n_unconverged = _forwarded('linear_solver', 'n_unconverged')

    # --- allocation -----------------------------------------------------------

    def prepare(self, domain) -> None:
        """Allocate every window buffer on the domain's physical window (re-allocates on a second call: never after
        fixed cells or losses were added)."""
        if domain.backend.name != self.backend:
            raise ValueError(f"{self.label()}: the system was built for the {self.backend} backend, the domain runs on "
                             f"{domain.backend.name}")
        self.domain = domain
        self.dimensions = domain.dimensions
        xp = self.xp
        if self.dimensions == 3:
            self._prepare_window_3d(domain)
        else:
            nx, ny = domain.grid.nx, domain.grid.ny
            self.grid_shape = (nx, ny)

            window_x, window_y = domain.physical_window()
            x_start, x_stop, _ = window_x.indices(nx)
            y_start, y_stop, _ = window_y.indices(ny)
            self.window = (slice(x_start, x_stop), slice(y_start, y_stop))
            window_shape = (x_stop - x_start, y_stop - y_start)
            self.window_shape = window_shape
            self.n_window = window_shape[0] * window_shape[1]

            dx_cells, dy_cells = domain.cell_widths()
            self.dx_cells = np.asarray(dx_cells, dtype=np.float64)
            self.dy_cells = np.asarray(dy_cells, dtype=np.float64)
            self.dx_window = self.dx_cells[x_start:x_stop]
            self.dy_window = self.dy_cells[y_start:y_stop]

            dtype = self.dtype
            self.dx_window_device = xp.asarray(self.dx_window, dtype=dtype)
            self.dy_window_device = xp.asarray(self.dy_window, dtype=dtype)
            # exact face areas / widths / volumes of the domain's grid ((x, y), (r, z), (r, phi), (r, theta))
            # (an order m != 0 on (r, z): rings of angle pi, raises on any other grid)
            self.metric = window_metric(self.dx_window, self.dy_window, domain.coordinates, self.axisymmetric,
                                        self.azimuthal_order)
            self.metric_3d = None
            # cell area [m^2] (planar) or volume [m^3] (axisymmetric): every source, loss and capacity term scales by it
            self.cell_area = xp.asarray(self.metric.volume.full(), dtype=dtype)
            # m^2 / r_c^2 (wx, 1) of an order m != 0 (x = r from the window's x_lo edge), None at m = 0
            self._azimuthal_factor = None
            if self.azimuthal_order:
                r_faces = face_positions(self.dx_window, 0.0)
                r_centres = 0.5 * (r_faces[:-1] + r_faces[1:])
                self._azimuthal_factor = xp.asarray(
                    (self.azimuthal_order ** 2 / r_centres ** 2)[:, None], dtype=dtype)
            # device face-area factors and physical lengths (1D factors; the polar r_c dphi lengths one window array)
            self._half_ratios = None   # of the previous window: the owner sets them again after prepare
            self._stretched = False   # set_coordinate_stretch (its metric is replaced above): the owner sets it again
            self._geometry = FaceGeometry(self.metric, dtype, xp)
        dtype = self.dtype
        window_shape = self.window_shape
        from ..solvers.diffusion_direct import DiffusionDirectSolver
        if isinstance(self.linear_solver, DiffusionDirectSolver):   # unknowns = window cells in C order
            self.linear_solver.grid_shape = tuple(window_shape)
        self.rhs = xp.zeros(self.n_window, dtype=dtype)          # eliminated rhs (solved)
        self.rhs2d = self.rhs.reshape(window_shape)
        self.unknown = xp.zeros(self.n_window, dtype=dtype)      # u - reference
        self.unknown2d = self.unknown.reshape(window_shape)
        self.extra_diag = xp.zeros(window_shape, dtype=dtype)    # diagonal loss conductance [c]
        self.extra_rhs = xp.zeros(window_shape, dtype=dtype)     # diagonal loss drive [c u]
        self.fixed_user = xp.zeros(window_shape, dtype=xp.bool_)
        self.fixed_user_values = xp.zeros(window_shape, dtype=dtype)
        # host flag: False while no set_fixed ran (fixed_user all False), so assemblies skip the held-face branches
        self._maybe_held = False
        self.held_wall = None   # (t_x, t_y) interior-face held-edge fractions of set_held_wall (2D cut cells)
        # insulated-wall cut cells (2D): material_index test, the conducting cells the walls were located on (device
        # bool, re-located when an assembly's pattern differs: k(T)), (a_x, a_y) face apertures, host volume fractions
        self._insulated_wall_test = None
        self._insulated_wall_conducting = None
        self.n_insulated_wall_locations = 0
        # cross term: kxy_active decided (one host sync) at the first assembly and after the owner sets
        # cross_term_dirty (its materials_changed of the xy array), not at every re-assembly
        self.cross_term_dirty = True
        self._kxy_active = False
        self.apertures = None
        self.volume_fraction = None
        self.geometric_cell_area = self.cell_area   # cell_area before volume fractions (dissipation_density divisor)
        # perimeter losses of add_surface_loss [c] / [c u] (totals inside extra_diag / extra_rhs that volume fractions
        # never rescale; None = none) and the owner's hook volume_fraction_listener(ratio) (outline flux densities)
        self.surface_diag = None
        self.surface_rhs = None
        self._rhs_full_buffer = xp.zeros(window_shape, dtype=dtype)   # un-eliminated rhs, written by build_rhs
        # (no CG solution vector: solve() iterates on the unknown itself, shifted to w = u - u_fix and back; the
        # residual / direction workspace is the PCGSolver's, sized at assemble)

        self.pattern = None            # CSR index structure, reused across rebuilds
        self._fused_geometry = None    # (FaceGeometry, packed 1D factors, offsets) of the fused re-assembly
        self._fused_faces = None       # (host key, device table) of the fused re-assembly's outer-face parameters
        # an assembly is kept (_keep_assembly until _release_assembly). Its A_eff (conduction + losses + capacity, rows
        # of fixed cells included) is never kept as a CSR: everything that read it takes the kept face conductances
        # (off_diagonal_product, crossing_outflow) or the transient full_operator(), one device CSR (A_solve) per
        # assembly instead of two (5 / 7 value entries per cell: 40 / 56 B in float64)
        self.assembled = False
        self._conduction_diagonal = None   # diag(A) of the last assembly without losses / capacity, flat
        self.azimuthal_diagonal = None     # _azimuthal_diagonal of the last assembly (inside the conduction diagonal)
        self._loss_anchor_cells = None     # extra_diag > 0 at the last assembly (anchors of its check)
        self.rhs_full = None          # un-eliminated rhs of the last build_rhs (2D); None before it
        self.rhs_source = None        # source [c u] of the last transient build_rhs (balance_terms); None before one
        self.rhs_drive = None          # boundary + loss drive [c u] (2D)
        self.face_terms = None         # {face: (cells, conductance, rhs)} of the last assembly
        self.face_conductances = None  # interior (conductance_x, conductance_y) [c] of the last assembly
        # phi wrap (polar 2D / cylindrical 3D, metric wrap_sign s = +-1): conductance (nx,) (3D: (nx, nz)) of the last
        # assembly's face j = ny-1 | j = 0
        metric = self.metric if self.metric is not None else self.metric_3d
        self.wrap_sign = 0 if metric is None else metric.wrap_sign
        self.wrap_conductance = None
        self.assembled_c_xx = None     # owned solve-dtype copies of the last assembly's c_xx / c_yy (/ c_zz in 3D)
        self.assembled_c_yy = None
        self.assembled_c_zz = None
        self.cross = None                # CrossQuads of the last assembly (2D c_xy != 0), None without a cross term
        self._lower_cell_shares = None   # fv_diffusion_3d.face_lower_shares of the last assembly, filled by dissipation_density
        self.A_solve = None
        self.inverse_diagonal = None   # Jacobi preconditioner 1 / diag(A_solve), flat
        self.free = None
        self.rhs_offset = None
        self.fixed_values = None       # window values of the fixed cells (0 on free cells), added back after CG
        self.capacity_over_dt = None
        self.anchor_signature = None       # uint8 anchor code (_anchor_code) of the last checked assembly
        # gpu re-assembly with a PCG solver: (device bool unchanged, code, _label_anchors arguments), read by solve()
        self._pending_anchor_check = None
        self.operator_dirty = True

    def _prepare_window_3d(self, domain):
        """3D part of prepare: window slices, per-axis widths, the metric ((x, y, z) or a cylindrical (r, phi, z)
        sector of a polar Domain3D, symmetry 2.21) and the cell volumes (kept as cell_area)."""
        if self.axisymmetric:
            raise ValueError(f"{self.label()}: axisymmetric (r, z) geometry needs a 2D domain, got a 3D one")
        self.metric = None   # 3D: metric_3d
        self._azimuthal_factor = None   # axisymmetric (and so an azimuthal order) raised above
        self.grid_shape = tuple(domain.materials.shape)
        self.window = tuple(domain.physical_window())
        self.window_shape = tuple(window.stop - window.start for window in self.window)
        self.n_window = int(np.prod(self.window_shape))
        self.dx_cells, self.dy_cells, self.dz_cells = (np.asarray(widths, dtype=np.float64)
                                                       for widths in domain.cell_widths())
        self.dx_window, self.dy_window, self.dz_window = (
            widths[window] for widths, window in zip((self.dx_cells, self.dy_cells, self.dz_cells), self.window))
        self.metric_3d = window_metric_3d(self.dx_window, self.dy_window, self.dz_window, domain.coordinates)
        # device face-area factors and physical lengths (small: 1D factors, lengths at most (wx, wy, 1))
        self._half_ratios = None   # of the previous window: the owner sets them again after prepare
        self._stretched = False
        self._geometry = FaceGeometry(self.metric_3d, self.dtype, self.xp)
        # cell volume [m^3]: every source, loss and capacity term scales with it (product of the device factors)
        x_factor, y_factor, z_factor = (self.xp.asarray(factor, dtype=self.dtype)
                                        for factor in self.metric_3d.volume.factors())
        self.cell_area = x_factor * y_factor * z_factor

    # --- window helpers ---------------------------------------------------------

    @property
    def faces(self) -> tuple:
        """Outer face names of the window: FACES, FACES_3D on a 3D domain."""
        return FACES_3D if self.dimensions == 3 else FACES

    @property
    def geometry_3d(self):
        """FaceGeometry of a 3D window (device face-area factors and lengths; fv_diffusion_3d helpers), else None."""
        return self._geometry if self.dimensions == 3 else None

    @property
    def face_geometry(self):
        """FaceGeometry of the window (2D or 3D; the assembly's face areas and lengths in the solve dtype)."""
        return self._geometry

    def set_half_cell_ratios(self, axis, lower, upper) -> None:
        """Owner opt-in (after prepare, which resets it): along `axis` each cell's half toward its lower / upper face
        has the resistance (ratio x L) / (2 c A) instead of L / (2 c A) (host (n,) arrays, finite and > 0; core
        FaceGeometry half_ratios), in the interior faces, the held-free faces, the outer faces, the flux / dissipation
        post-processing and both assembly paths. For a resistance that varies inside a cell with a known weight: the
        psi = r A_phi form of magnetostatics (c = nu / r_c, exact half cells (L / 2)(r_c -+ L / 4) / nu). Refused with
        a c_xy term, cut-cell walls or held edges (their formulas assume L / 2 halves). Marks the operator dirty."""
        if getattr(self, '_geometry', None) is None:
            raise RuntimeError(f"{self.label()}: set_half_cell_ratios needs a prepared window")
        ndim = len(self.window_shape)
        if not 0 <= int(axis) < ndim:
            raise ValueError(f"{self.label()}: half-cell ratios: axis must be in [0, {ndim}), got {axis!r}")
        axis = int(axis)
        count = self.window_shape[axis]
        ratios = []
        for name, values in (('lower', lower), ('upper', upper)):
            values = np.array(values, dtype=np.float64).reshape(-1)
            if values.size != count or not np.all(np.isfinite(values) & (values > 0.0)):
                raise ValueError(f"{self.label()}: {name} half-cell ratios along axis {axis} must be {count} finite "
                                 'values > 0')
            ratios.append(values)
        half_ratios = list(self._half_ratios or (None,) * ndim)
        half_ratios[axis] = tuple(ratios)
        self._half_ratios = tuple(half_ratios)
        metric = self.metric_3d if self.dimensions == 3 else self.metric
        self._geometry = FaceGeometry(metric, self.dtype, self.xp, self._half_ratios)
        self.operator_dirty = True

    def set_coordinate_stretch(self, half_ratios, area_factors) -> None:
        """Owner opt-in (after prepare, which drops it; once per prepare; 2D (x, y) planar windows only): a separable
        coordinate stretch of the window (an infinite-element layer: fem.infinite_elements.TensorLayerStretch) as
        per-axis half-cell ratios (None or (lower, upper): set_half_cell_ratios) and per-axis transverse face-area
        factors (None or (n,) host arrays, finite and > 0): the faces normal to the other axis take factor[i] along
        this one (the x faces of row j have the area dy_j x area_factors[1][j]). Every face formula reads the stretched
        metric / FaceGeometry (both assembly paths, flux and dissipation post-processing, error indicator); cell
        volumes (sources, losses, capacities, densities) stay physical: the owner keeps those terms out of the
        stretched cells. Marks the operator dirty."""
        if self.dimensions != 2 or self.metric is None or not self.metric.cartesian_planar:
            raise NotImplementedError(f"{self.label()}: a coordinate stretch needs a planar (x, y) 2D window, got "
                                      f"{'a 3D one' if self.dimensions == 3 else self.metric.label()}")
        if self._stretched:
            raise RuntimeError(f"{self.label()}: the window is already stretched (one coordinate stretch per prepare)")
        if len(half_ratios) != 2 or len(area_factors) != 2:
            raise ValueError(f"{self.label()}: a coordinate stretch needs one half-ratio pair and one area factor "
                             'entry per axis (2)')
        factors = []
        for axis, values in enumerate(area_factors):
            if values is not None:
                values = np.array(values, dtype=np.float64).reshape(-1)
                if values.size != self.window_shape[axis] or not np.all(np.isfinite(values) & (values > 0.0)):
                    raise ValueError(f"{self.label()}: area factors along axis {axis} must be "
                                     f'{self.window_shape[axis]} finite values > 0')
            factors.append(values)
        metric = self.metric
        x_area, y_area = metric.x_face_area, metric.y_face_area
        if factors[1] is not None:
            x_area = Separable(x_area.along_x, x_area.along_y * factors[1])
        if factors[0] is not None:
            y_area = Separable(y_area.along_x * factors[0], y_area.along_y)
        self.metric = replace(metric, x_face_area=x_area, y_face_area=y_area)
        self._geometry = FaceGeometry(self.metric, self.dtype, self.xp, self._half_ratios)
        self._stretched = True
        for axis, ratios in enumerate(half_ratios):
            if ratios is not None:
                self.set_half_cell_ratios(axis, *ratios)   # rebuilds the FaceGeometry from the stretched metric
        self.operator_dirty = True

    def held_mask(self):
        """The held-cell mask the face formulas of the last assembly used (fixed_user), None while no cell was ever
        held (the adjoint gradient of core.fv_adjoint)."""
        return self._held_cells

    def window_mask(self, mask, label):
        """Window view (bool) of a full-grid mask; ValueError naming `label` for another shape."""
        mask = self.xp.asarray(mask)
        if mask.shape != self.grid_shape:
            raise ValueError(
                f"{label}: mask must be a full-grid {self.grid_shape} boolean array, "
                f"got shape {mask.shape}")
        return mask[self.window].astype(np.bool_, copy=False)

    def window_values(self, value, label, dtype):
        """0-d device array for a scalar; window view cast to dtype for a full-grid array (3D also an (nx, ny, 1)
        layer, broadcast along z: BuildContext.eval_field's x, y values; a BoxValues of z-dependent ones)."""
        if isinstance(value, BoxValues):
            return value.window_array(self.window, dtype)
        values = self.xp.asarray(value, dtype=dtype)
        if values.ndim == 0:
            return values
        if len(self.grid_shape) == 3 and values.shape == self.grid_shape[:2] + (1,):
            return values[self.window[0], self.window[1]]
        if values.shape != self.grid_shape:
            raise ValueError(
                f"{label} must be a scalar or a full-grid {self.grid_shape} array, "
                f"got shape {values.shape}")
        return values[self.window]

    def add_masked(self, target, mask_window, value, label) -> None:
        """target += value under mask_window, in place (target window-shaped; value as window_values); a BoxValues
        adds on its box only (box-sized temporary)."""
        if isinstance(value, BoxValues):
            value.add_masked_to(target, mask_window, self.window)
            return
        target += self.xp.where(mask_window, self.window_values(value, label, target.dtype), target.dtype.type(0))

    def copy_masked(self, target, mask_window, value, label) -> None:
        """target = value under mask_window, in place (as add_masked)."""
        if isinstance(value, BoxValues):
            value.copy_masked_to(target, mask_window, self.window)
            return
        self.xp.copyto(target, self.window_values(value, label, target.dtype), where=mask_window)

    def cell_volume(self, ix, iy, iz=None) -> float:
        """Host float64 area [m^2] (planar) or volume [m^3] (axisymmetric; 3D: (ix, iy, iz)) of a full-grid window
        cell, as cell_area (insulated-wall volume fractions only once located: the first assembly)."""
        if iz is not None:
            volume = self.metric_3d.volume
            i, j, k = (index - window.start for index, window in zip((ix, iy, iz), self.window))
            return float(volume.along_x[i] * volume.along_y[j] * volume.along_z[k])
        volume = self.metric.volume
        i, j = ix - self.window[0].start, iy - self.window[1].start
        fraction = 1.0 if self.volume_fraction is None else float(self.volume_fraction[i, j])
        return float(volume.along_x[i] * volume.along_y[j]) * fraction

    def require_window_cell(self, ix, iy, label, iz=None):
        """ValueError naming `label` when full-grid cell (ix, iy) (3D: (ix, iy, iz)) lies outside the solve window."""
        cell = (ix, iy) if iz is None else (ix, iy, iz)
        cell_text = '(' + ', '.join(str(index) for index in cell) + ')'
        if len(cell) != len(self.window):
            raise ValueError(f"{label} needs a {len(self.window)}D cell index on this domain, got {cell_text}")
        if not all(window.start <= index < window.stop for index, window in zip(cell, self.window)):
            ranges = ', '.join(f'{axis} [{window.start}, {window.stop})' for axis, window in zip('xyz', self.window))
            raise ValueError(f"{label} cell {cell_text} lies outside the solve window {ranges}")

    # --- problem setup ----------------------------------------------------------

    def set_insulated_wall_test(self, material_index) -> None:
        """Cut cells (2D): locate the curved insulated walls at the next assembly from material_index(x, y)
        (host, 1 + material, model.boundary_locator) and that assembly's conducting cells (core.cut_cells), again at
        every assembly whose conducting cells differ (k(T), sigma(T))."""
        self._insulated_wall_test = material_index
        self._insulated_wall_conducting = None
        self.operator_dirty = True

    def set_insulated_walls(self, geometry):
        """Apply core.cut_cells insulated_wall_geometry (aperture_x (nx-1, ny), aperture_y (nx, ny-1), volume_fraction
        (nx, ny)) or None (no walls): cell_area = geometric_cell_area x the fractions, the volumetric losses added so far
        follow (add_surface_loss totals do not), volume_fraction_listener gets the ratio new / old; returns that ratio
        (window device array, solve dtype), None when neither the old nor the new state has walls."""
        xp = self.xp
        if geometry is None and self.volume_fraction is None:
            return None
        old = np.ones(self.window_shape) if self.volume_fraction is None else self.volume_fraction
        if geometry is None:
            self.apertures, self.volume_fraction = None, None
            new = np.ones(self.window_shape)
        else:
            aperture_x, aperture_y, volume_fraction = geometry
            self.apertures = (xp.asarray(aperture_x, dtype=self.dtype), xp.asarray(aperture_y, dtype=self.dtype))
            self.volume_fraction = np.asarray(volume_fraction, dtype=np.float64)
            new = self.volume_fraction
        ratio = xp.asarray(new / old, dtype=self.dtype)
        self.cell_area = self.geometric_cell_area * xp.asarray(new, dtype=self.dtype)
        for total, surface in ((self.extra_diag, self.surface_diag), (self.extra_rhs, self.surface_rhs)):
            if surface is not None:
                total -= surface
            total *= ratio
            if surface is not None:
                total += surface
        if self.volume_fraction_listener is not None:
            self.volume_fraction_listener(ratio)
        self.operator_dirty = True
        return ratio

    def set_held_wall(self, fraction_x, fraction_y, located_x, located_y) -> None:
        """Cut cells (2D): on the located interior faces (bool (nx-1, ny) / (nx, ny-1) windows) the held cell's edge
        lies at fraction t of the centre spacing from the free cell (face_conductances held_wall); later calls win."""
        xp = self.xp
        if self.held_wall is None:
            self.held_wall = (xp.full(located_x.shape, np.nan, dtype=self.dtype),
                              xp.full(located_y.shape, np.nan, dtype=self.dtype))
        for stored, fraction, located in zip(self.held_wall, (fraction_x, fraction_y), (located_x, located_y)):
            xp.copyto(stored, xp.asarray(fraction, dtype=self.dtype), where=xp.asarray(located))
        self.operator_dirty = True

    @property
    def _held_cells(self):
        """fixed_user for the held-face formulas, None while no cell was ever held (no per-assembly where pairs)."""
        return self.fixed_user if self._maybe_held else None

    def set_fixed(self, mask_window, values_window) -> None:
        """Hold the unknown at values_window (0-d or window-shaped, solve dtype) on the masked window cells."""
        self.xp.copyto(self.fixed_user_values, values_window, where=mask_window)
        self.fixed_user |= mask_window
        self._maybe_held = True
        self.xp.copyto(self.unknown2d, values_window, where=mask_window)
        held_only = (not self._operator_dirty or self._held_values_only_change) and self.assembled
        self.operator_dirty = True
        self._held_values_only_change = held_only

    def refresh_held_values(self) -> bool:
        """Re-eliminate the last assembly with the current held values (set_fixed alone ran since, on cells already
        held): fixed_values, coupling and rhs_offset, no Laplacian, anchor check or factorisation; False (nothing done:
        assemble) when anything else changed or a new cell was held (one sync)."""
        if not self._held_values_only_change:
            return False
        xp = self.xp
        if bool(xp.count_nonzero(self.fixed_user) != self._assembled_held_count):   # set_fixed only adds cells
            return False
        fixed = self.free == 0
        # held cells take the new values, pinned (unconnected) cells keep theirs: assemble's fixed_values
        fixed_values = xp.where(self.fixed_user, self.fixed_user_values, self.fixed_values).astype(self.dtype,
                                                                                                    copy=False)
        # free rows: A_eff u_fix = its off-diagonal part (fixed_values vanish on free cells); fixed rows are masked
        coupling_to_fixed = self._off_diagonal_product(fixed_values)
        self.rhs_offset = self.free * (self.rhs_drive - coupling_to_fixed)
        xp.copyto(self.unknown2d, fixed_values, where=fixed)
        self.fixed_values = fixed_values
        self.n_held_refreshes += 1
        self.operator_revision += 1
        self.operator_dirty = False
        return True

    def add_diagonal_loss(self, mask_window, coefficient_window, external_window, reference) -> None:
        """Add a volumetric loss coefficient [c / m^2] * (u - external) on the masked window cells."""
        conductance = self.xp.where(mask_window, coefficient_window * self.cell_area, 0.0)
        self.extra_diag += conductance
        self.extra_rhs += conductance * (external_window - reference)
        self._mark_diagonal_changed()

    def add_surface_loss(self, mask_window, conductance_window, external_window, reference) -> None:
        """Add a perimeter loss of total conductance [c] per cell (not per volume) * (u - external) on the masked window
        cells (cut-cell convection); insulated-wall volume fractions never rescale it."""
        xp = self.xp
        conductance = xp.where(mask_window, xp.asarray(conductance_window, dtype=self.dtype), 0.0).astype(
            self.dtype, copy=False)
        drive = (conductance * (external_window - reference)).astype(self.dtype, copy=False)
        if self.surface_diag is None:
            self.surface_diag = xp.zeros(self.window_shape, dtype=self.dtype)
            self.surface_rhs = xp.zeros(self.window_shape, dtype=self.dtype)
        self.surface_diag += conductance
        self.surface_rhs += drive
        self.extra_diag += conductance
        self.extra_rhs += drive
        self._mark_diagonal_changed()

    def set_diagonal_loss(self, mask_window, coefficient_window, external_window, reference) -> None:
        """Replace (set, not add) the volumetric loss on the masked window cells by coefficient [c / m^2] * (u -
        external): a term re-evaluated per iteration or cleared on some cells (coefficient 0; it also drops an
        add_surface_loss term there, which no caller combines with it today)."""
        conductance = coefficient_window * self.cell_area
        self.xp.copyto(self.extra_diag, conductance, where=mask_window)
        self.xp.copyto(self.extra_rhs, conductance * (external_window - reference), where=mask_window)
        self._mark_diagonal_changed()

    def add_cell_loss(self, cells, conductance_change, drive_change) -> None:
        """Add conductance [c] to the diagonal and drive [c u] to the rhs of flat window cells (unique indices; the
        changes may be negative: a loss re-linearised per solve, e.g. heat radiation)."""
        self.extra_diag.reshape(-1)[cells] += conductance_change
        self.extra_rhs.reshape(-1)[cells] += drive_change
        self._mark_diagonal_changed()

    def add_loss_drive(self, change) -> None:
        """Add a window array [c u] to the drive of the losses on the current assembly, whose operator and factor stay:
        taken by the next build_rhs (and by later assemblies). RuntimeError while the operator is stale."""
        if not self.assembled or self.operator_dirty:
            raise RuntimeError(f'{self.label()}: add_loss_drive needs a current assembly')
        change = change.astype(self.dtype, copy=False)
        self.extra_rhs += change
        self.rhs_drive += change
        self.rhs_offset += self.free * change

    def assemble(self, c_xx, c_yy, c_xy, bcs, reference, capacity_over_dt=None, c_zz=None,
                 check_anchors: bool = True) -> None:
        """Assemble A_eff = A + diag(losses) (+ diag(C/dt)), eliminate fixed cells, check anchors, rebuild Jacobi;
        c arrays window-shaped device arrays (3D: c_zz required, c_xy must be 0), capacity_over_dt a window array [c]
        or None. Held cells are ideal (c -> inf): their value sits on their faces toward free cells, whatever their
        own coefficient. check_anchors=False skips the anchor check (caller guarantees an unchanged c > 0 pattern);
        after mark_coefficients_changed alone it runs only when a c > 0 / C/dt > 0 pattern moved. A re-assembly on the
        kept plain pattern runs the fused kernels (FUSED_REASSEMBLY)."""
        dtype = self.dtype
        xp = self.xp
        self._release_assembly()
        c_xx = xp.array(c_xx, dtype=dtype)   # owned copies: the flux / dissipation post-processing reads them later
        c_yy = xp.array(c_yy, dtype=dtype)
        if self.cross_term_dirty:
            self._kxy_active = c_xy is not None and bool(array_module_of(c_xy).any(c_xy))
            self.cross_term_dirty = False
        if self._half_ratios is not None and (self._kxy_active or self.held_wall is not None
                                              or self.apertures is not None or self._insulated_wall_test is not None):
            raise NotImplementedError(f"{self.label()}: half-cell ratios (set_half_cell_ratios) cannot be combined "
                                      'with a c_xy cross term or cut-cell walls / held edges')
        if self.dimensions == 3:
            if c_zz is None:
                raise ValueError(f"{self.label()}: a 3D assembly needs the c_zz coefficients")
            if self._kxy_active:
                raise NotImplementedError(f"{self.label()}: xy cross conduction is not available in 3D: set the xy "
                                          "component to 0.")
            c_zz = xp.array(c_zz, dtype=dtype)
        else:
            c_zz = None
        if self._fused_reassembly_applies(c_xx, c_yy, capacity_over_dt, c_zz):
            self._assemble_fused(c_xx, c_yy, c_zz, bcs, reference, capacity_over_dt, check_anchors)
            return
        if self.dimensions == 3:
            operator, rhs_bc, self.pattern, face_conductances_xy, face_terms, wrap_conductance = build_laplacian(
                (c_xx, c_yy, c_zz), self._geometry, bcs,
                pattern=self.pattern, dtype=dtype, reference=reference, held=self._held_cells)
            cross = None
        else:
            if self._insulated_wall_test is not None:   # cut cells: the walls of this assembly's conducting cells
                conducting = (c_xx > 0) & (c_yy > 0)
                located = self._insulated_wall_conducting
                # re-located when the pattern changed (one sync; check_anchors=False promises an unchanged pattern)
                if located is None or (check_anchors and not bool(xp.array_equal(located, conducting))):
                    from .cut_cells import locate_insulated_walls
                    ratio = self.set_insulated_walls(
                        locate_insulated_walls(self, conducting, self._insulated_wall_test))
                    self._insulated_wall_conducting = conducting
                    self.n_insulated_wall_locations += 1
                    if capacity_over_dt is not None and ratio is not None:   # computed on the previous areas
                        capacity_over_dt = xp.asarray(capacity_over_dt, dtype=dtype) * ratio
                    del ratio   # a window array: not held through the assembly and the solver setup
                del conducting, located
            # kept for the cross flux / dissipation post-processing (the operator raises off a Cartesian plane)
            cross = (cross_quads(c_xx, c_yy, c_xy, self.dx_window, self.dy_window, dtype, self._held_cells)
                     if self._kxy_active and (self.metric is None or self.metric.cartesian_planar) else None)
            operator, rhs_bc, self.pattern, face_conductances_xy, face_terms, wrap_conductance = (
                build_anisotropic_laplacian(
                    c_xx, c_yy, c_xy, self.dx_window, self.dy_window, bcs,
                    pattern=self.pattern, dtype=dtype, reference=reference, held=self._held_cells, metric=self.metric,
                    held_wall=self.held_wall, apertures=self.apertures, kxy_active=self._kxy_active, cross=cross,
                    geometry=self._geometry))
        pattern = self.pattern
        # the per-entry assembly maps: re-assemblies on a plain pattern run the fused kernels (indptr / indices only),
        # so the gathered pattern holds one map at a time (its slot_positions become the elimination's entry_rows in
        # place) and none after the elimination (full_operator rebuilds its slot positions transiently); a system that
        # re-assembles through build_laplacian (c_xy, phi wrap, cut cells, held edges set later) keeps both: no
        # rebuild (a sync) per step (a no-op while kept)
        fused_pattern = self._fused_pattern()
        if fused_pattern:
            pattern.take_entry_rows()
        else:
            pattern.keep_assembly_maps()
        diagonal_positions = pattern.diagonal_positions
        window_shape = self.window_shape
        n_window = self.n_window

        # window temporaries are deleted at their last read: the anchor check and the elimination below are the
        # assembly's peak (core.memory_estimate._assembly_stage_bytes lists what each stage holds)
        diagonal_extra = self.extra_diag.copy()
        if capacity_over_dt is not None:
            capacity_over_dt = xp.asarray(capacity_over_dt, dtype=dtype)
            diagonal_extra += capacity_over_dt
        effective_data = operator.data   # modified in place: `operator` becomes A_eff
        azimuthal_diagonal = self._azimuthal_diagonal(c_xx)   # order m != 0: part of the conduction diagonal
        if azimuthal_diagonal is not None:
            effective_data[diagonal_positions] += azimuthal_diagonal.ravel()
        conduction_diagonal = effective_data[diagonal_positions]   # a copy: refresh_diagonal re-adds the losses to it
        effective_data[diagonal_positions] += diagonal_extra.ravel()
        del diagonal_extra

        # Cells with an empty row (no conduction, loss or capacity) are pinned at their current value.
        effective_diagonal = effective_data[diagonal_positions].reshape(window_shape)
        unconnected = (effective_diagonal <= 0) & ~self.fixed_user
        del effective_diagonal
        fixed = self.fixed_user | unconnected
        fixed_values = xp.where(self.fixed_user, self.fixed_user_values,
                                xp.where(unconnected, self.unknown2d, 0.0)).astype(dtype, copy=False)
        del unconnected
        loss_anchor_cells = self.extra_diag > 0
        self._run_anchor_check(check_anchors, c_xx, c_yy, fixed, capacity_over_dt, face_terms, c_zz, loss_anchor_cells)
        self._release_compared_terms()

        # CG unknown w = u - u_fix (0 on fixed cells): A_solve = D_free A_eff D_free + D_fixed, rhs_offset = D_free (rhs
        # - A_eff u_fix). Keeping u_fix [u] out of b keeps every entry of b in [c u], so the tolerance relative to ||b||
        # does not depend on the coefficient scale (eps0-scaled rows used to stop after a few iterations).
        free = (~fixed).astype(dtype)
        # A_eff u_fix is read first: the elimination then overwrites A_eff's values IN PLACE with A_solve's (one value
        # array per assembly, never A_eff beside A_solve); nothing below reads A_eff (full_operator rebuilds it)
        coupling_to_fixed = operator.dot(fixed_values.ravel()).reshape(window_shape)
        del operator
        solve_data = effective_data
        del effective_data
        _eliminate_fixed_entries(solve_data, pattern.entry_rows, pattern.indices, free.ravel(), solve_data)
        if fused_pattern:
            pattern.release_assembly_maps()
        solve_data[diagonal_positions] += fixed.ravel().astype(dtype)
        self.A_solve = sparse_module(self.backend).csr_matrix((solve_data, pattern.indices, pattern.indptr),
                                                              shape=(n_window, n_window))
        rhs_drive = rhs_bc   # owned (build_laplacian's boundary rhs): the loss drives are added in place
        del rhs_bc
        rhs_drive += self.extra_rhs
        self.rhs_offset = free * (rhs_drive - coupling_to_fixed)
        del coupling_to_fixed
        if self._keeps_inverse_diagonal():
            self.inverse_diagonal = 1.0 / solve_data[diagonal_positions]
        xp.copyto(self.unknown2d, fixed_values, where=fixed)
        # the last window temporary goes before the solver setup (a multigrid setup or a factor plan is the build peak
        # of those solvers; a deferred anchor check holds its own reference): A_solve is the one kept CSR
        del fixed
        self._factorize_solver()
        self._keep_assembly(conduction_diagonal, azimuthal_diagonal, fixed_values, free, capacity_over_dt,
                            loss_anchor_cells, rhs_drive, face_terms, face_conductances_xy, wrap_conductance,
                            (c_xx, c_yy, c_zz), cross, reference)

    def _release_assembly(self) -> None:
        """Drop the previous assembly before a full one builds its successor (both paths reproduce every array), so a
        re-assembly never holds two operators, two sets of assembly vectors or (any solver with release_operator: a
        PCGSolver, a wrapper such as magnetic's KeptPreconditionerSolver) the solver's binding beside the new ones while
        the solver sets up (a multigrid setup is the peak; the estimate books one assembly). Kept until the anchor check
        (_release_compared_terms): what its shortcut compares (assembled coefficients, C/dt); kept: the anchor code and
        the solution. A failed assembly leaves operator_dirty set, so every reader raises until the next one."""
        self._operator_dirty = True   # not the setter: the change marks steer this assembly's anchor shortcut
        self.assembled = False
        self.A_solve = None
        self._conduction_diagonal = self.azimuthal_diagonal = self._loss_anchor_cells = None
        self.fixed_values = self.free = self.rhs_offset = self.rhs_drive = self.inverse_diagonal = None
        self.face_terms = self.face_conductances = self.wrap_conductance = self.cross = None
        self._lower_cell_shares = None
        release = getattr(self.linear_solver, 'release_operator', None)   # duck-typed: wrappers unbind theirs too
        if release is not None:
            release()

    def _release_compared_terms(self) -> None:
        """Drop the previous assembly's coefficients and C/dt once this assembly's anchor check has compared them (a
        deferred gpu check holds only the new ones), so the solver setup that follows never holds two coefficient sets
        (ndim window arrays of the solve dtype); _keep_assembly stores the new ones after it."""
        self.assembled_c_xx = self.assembled_c_yy = self.assembled_c_zz = None
        self.capacity_over_dt = None

    def _keep_assembly(self, conduction_diagonal, azimuthal_diagonal, fixed_values, free, capacity_over_dt,
                       loss_anchor_cells, rhs_drive, face_terms, face_conductances, wrap_conductance, coefficients,
                       cross, reference) -> None:
        """Store what the post-processing and the refresh paths read of an assembly (both assembly paths); no A_eff CSR
        (full_operator rebuilds it from these)."""
        self.assembled = True
        self.fixed_values = fixed_values
        self.free = free
        self.capacity_over_dt = capacity_over_dt
        self._conduction_diagonal = conduction_diagonal
        self.azimuthal_diagonal = azimuthal_diagonal
        self._loss_anchor_cells = loss_anchor_cells
        self.rhs_drive = rhs_drive
        self.face_terms = face_terms
        self.face_conductances = face_conductances
        self.wrap_conductance = wrap_conductance
        self.assembled_c_xx, self.assembled_c_yy, self.assembled_c_zz = coefficients
        self.cross = cross
        self.assembled_reference = reference   # the unknown's reference of the face rhs terms (update_face_value)
        self._lower_cell_shares = None
        self._assembled_held_count = self.xp.count_nonzero(self.fixed_user)   # refresh_held_values: no sync here
        self.n_assemblies += 1
        self.operator_revision += 1
        self.operator_dirty = False

    def _fused_reassembly_applies(self, c_xx, c_yy, capacity_over_dt, c_zz=None) -> bool:
        """True for a re-assembly the fused kernels cover: fused_reassembly, a kept plain 5 / 7-point pattern (no phi
        wrap, c_xy term, cut-cell walls or held edges) and window-shaped C-contiguous coefficients and C/dt (the kernels
        index raw pointers)."""
        pattern = self.pattern
        window_shape = tuple(self.window_shape)

        def window_array(array):
            return tuple(getattr(array, 'shape', ())) == window_shape and bool(array.flags.c_contiguous)
        return (self._fused_pattern() and pattern is not None and pattern.matches(window_shape)
                and window_array(c_xx) and window_array(c_yy)
                and (self.dimensions == 2 or window_array(c_zz))
                and (capacity_over_dt is None or window_array(capacity_over_dt)))

    def _fused_pattern(self) -> bool:
        """The operator-term conditions of _fused_reassembly_applies: fused_reassembly and a plain 5 / 7-point operator
        (no c_xy term, phi wrap, held edges, cut-cell walls or apertures)."""
        return (self.fused_reassembly and not self._kxy_active and not self.wrap_sign and self.held_wall is None
                and self._insulated_wall_test is None and self.apertures is None)

    def _fused_geometry_factors(self):
        """(packed 1D face-area / length factors, offsets) of the window (core.fv_diffusion_fused), built once per
        FaceGeometry."""
        if self._fused_geometry is None or self._fused_geometry[0] is not self._geometry:
            metric = self.metric_3d if self.dimensions == 3 else self.metric
            self._fused_geometry = (self._geometry,) + geometry_factors(metric, self.dimensions, self.dtype, self.xp,
                                                                        self._half_ratios)
        return self._fused_geometry[1:]

    def _fused_face_parameters(self, bcs, reference):
        """Device outer-face table of these BCs and reference (core.fv_diffusion_fused.face_parameters), uploaded
        only when it changed."""
        table = face_parameters(bcs, self.faces, float(reference))
        key = tuple(table.tolist())
        if self._fused_faces is None or self._fused_faces[0] != key:
            self._fused_faces = (key, self.xp.asarray(table, dtype=self.dtype))
        return self._fused_faces[1]

    def _assemble_fused(self, c_xx, c_yy, c_zz, bcs, reference, capacity_over_dt, check_anchors) -> None:
        """assemble on the kept pattern by the two fused kernels: entries, face terms, fixed cells; anchor check;
        elimination, Jacobi diagonal, rhs offset and the fixed cells' values. Stores what the reference path stores."""
        dtype = self.dtype
        xp = self.xp
        pattern = self.pattern
        window_shape = tuple(self.window_shape)
        n_window = self.n_window
        ndim = self.dimensions
        counts = window_shape + ((1,) if ndim == 2 else ())
        if capacity_over_dt is not None:
            capacity_over_dt = xp.asarray(capacity_over_dt, dtype=dtype)
        factors, offsets = self._fused_geometry_factors()
        parameters = self._fused_face_parameters(bcs, reference)
        azimuthal_diagonal = self._azimuthal_diagonal(c_xx)   # order m != 0: part of the conduction diagonal
        faces = self.faces
        interior_sizes = [n_window // window_shape[axis] * (window_shape[axis] - 1) for axis in range(ndim)]
        face_sizes = [n_window // window_shape[FACE_AXIS_3D[face]] for face in faces]
        face_total = sum(face_sizes)
        data = xp.empty(pattern.indices.shape, dtype=dtype)
        conduction_diagonal = xp.empty(n_window, dtype=dtype)
        interior = xp.empty(sum(interior_sizes), dtype=dtype)
        face_buffer = xp.empty(2 * face_total, dtype=dtype)
        fixed = xp.empty(window_shape, dtype=xp.bool_)
        fixed_values = xp.empty(window_shape, dtype=dtype)
        free = xp.empty(window_shape, dtype=dtype)
        rhs_drive = xp.empty(window_shape, dtype=dtype)
        grid, block = launch_shape(n_window)
        reassemble_entries(grid, block, (
            c_xx, c_yy, c_yy if c_zz is None else c_zz, self.fixed_user, factors, offsets, parameters,
            self.extra_diag if azimuthal_diagonal is None else azimuthal_diagonal, self.extra_diag,
            self.extra_diag if capacity_over_dt is None else capacity_over_dt, self.extra_rhs, self.fixed_user_values,
            self.unknown, pattern.indptr, data, conduction_diagonal, interior, face_buffer, fixed, fixed_values, free,
            rhs_drive, np.int32(counts[0]), np.int32(counts[1]), np.int32(counts[2]), np.int32(ndim),
            np.int32(azimuthal_diagonal is not None), np.int32(capacity_over_dt is not None)))
        sparse = sparse_module(self.backend)
        face_terms = {}
        start = 0
        for face, size in zip(faces, face_sizes):   # views of one buffer: conductances, then the rhs terms
            face_shape = tuple(count for axis, count in enumerate(window_shape) if axis != FACE_AXIS_3D[face])
            face_terms[face] = (face_cells(face, ndim), face_buffer[start:start + size].reshape(face_shape),
                                face_buffer[face_total + start:face_total + start + size].reshape(face_shape))
            start += size
        face_conductances = []
        start = 0
        for axis, size in enumerate(interior_sizes):
            interior_shape = tuple(count - (axis == other) for other, count in enumerate(window_shape))
            face_conductances.append(interior[start:start + size].reshape(interior_shape))
            start += size
        loss_anchor_cells = self.extra_diag > 0
        self._run_anchor_check(check_anchors, c_xx, c_yy, fixed, capacity_over_dt, face_terms, c_zz, loss_anchor_cells)
        self._release_compared_terms()

        solve_data = xp.empty_like(data)
        inverse_diagonal = xp.empty(n_window, dtype=dtype)   # the kernel's output (dropped: _keeps_inverse_diagonal)
        rhs_offset = xp.empty(window_shape, dtype=dtype)
        reassemble_elimination(grid, block, (
            data, pattern.indptr, pattern.indices, pattern.diagonal_positions, free, fixed, fixed_values, rhs_drive,
            solve_data, inverse_diagonal, rhs_offset, self.unknown, np.int32(n_window)))
        del data   # A_eff: no kept CSR (full_operator), so the solver setup never holds it beside A_solve
        self.A_solve = sparse.csr_matrix((solve_data, pattern.indices, pattern.indptr), shape=(n_window, n_window))
        self.rhs_offset = rhs_offset
        if self._keeps_inverse_diagonal():
            self.inverse_diagonal = inverse_diagonal
        del inverse_diagonal
        self._factorize_solver()
        self._keep_assembly(conduction_diagonal, azimuthal_diagonal, fixed_values, free, capacity_over_dt,
                            loss_anchor_cells, rhs_drive, face_terms, tuple(face_conductances), None,
                            (c_xx, c_yy, c_zz), None, reference)
        self.n_fused_assemblies += 1

    def _run_anchor_check(self, check_anchors, c_xx, c_yy, fixed, capacity_over_dt, face_terms, c_zz,
                          loss_anchor_cells) -> None:
        """The anchor check of an assembly (require_anchors and check_anchors); after a coefficient-only change
        (mark_coefficients_changed) the full check runs only when a c > 0 or C/dt > 0 cell differs from the last
        assembly (the gpu with a PCG solver reads that test at the next solve, as _check_anchors)."""
        if not (self.require_anchors and check_anchors):
            return
        arguments = (c_xx, c_yy, fixed, capacity_over_dt, face_terms, c_zz, loss_anchor_cells)
        kept_capacity = self.capacity_over_dt
        window_shape = tuple(self.window_shape)
        shortcut = (self._coefficients_only_change and self.anchor_signature is not None
                    and self._pending_anchor_check is None and self.assembled_c_xx is not None
                    and (capacity_over_dt is None) == (kept_capacity is None)
                    and (capacity_over_dt is None or tuple(capacity_over_dt.shape) == window_shape
                         == tuple(kept_capacity.shape)))
        if not shortcut:
            self._check_anchors(*arguments)
            return
        pairs = [(c_xx, self.assembled_c_xx), (c_yy, self.assembled_c_yy)]
        pairs.append(pairs[0] if c_zz is None else (c_zz, self.assembled_c_zz))
        pairs.append(pairs[0] if capacity_over_dt is None else (capacity_over_dt, kept_capacity))
        moved = axis_first_reduce(positive_pattern_moved, *(array for pair in pairs for array in pair),
                                  combine=lambda partials: partials.any())
        self.n_anchor_shortcuts += 1
        if self.backend == 'gpu' and isinstance(self.linear_solver, PCGSolver):
            self._pending_anchor_check = (self.xp.logical_not(moved), None, arguments)
        elif bool(moved):
            self._check_anchors(*arguments)

    def update_face_value(self, face, old_bc, new_bc) -> bool:
        """Replace one outer face's rhs term after a value-only change of its BCSide (same kind, h and conductance
        factor: a dirichlet value, neumann flux or robin external) in the last assembly: face_terms, rhs_drive and
        rhs_offset in place, no re-assembly; False (nothing done: assemble) when stale or the conductance changes."""
        if (self.operator_dirty or self.face_terms is None or face not in self.face_terms
                or (old_bc.kind, old_bc.h, old_bc.conductance_factor)
                != (new_bc.kind, new_bc.h, new_bc.conductance_factor)
                or (self.wrap_sign and face in ('y_lo', 'y_hi'))):   # joined faces: the assembly refuses any BC there
            return False
        cells, conductance, old_rhs = self.face_terms[face]
        # boundary_face_terms' rhs on the assembly's conductance (unchanged: same kind, h and factor), bit-identical
        if new_bc.kind == 'dirichlet':
            new_rhs = conductance * (new_bc.value - self.assembled_reference)
        elif new_bc.kind == 'robin':
            new_rhs = conductance * (new_bc.external - self.assembled_reference)
        else:   # neumann: value x face area (boundary_face_terms' own formula)
            new_rhs = self._geometry.outer_face_rhs(face, new_bc.value, old_rhs)
        change = new_rhs - old_rhs
        self.face_terms[face] = (cells, conductance, new_rhs)
        self.rhs_drive[cells] += change
        self.rhs_offset[cells] += self.free[cells] * change
        self.operator_revision += 1
        return True

    def refresh_diagonal(self) -> bool:
        """Re-add the current losses to the last assembly (elimination, rhs_offset, Jacobi) without the Laplacian or
        anchor check; False (nothing done: assemble) unless only losses changed and pinned / anchor cells stay."""
        if not self._diagonal_only_change:
            return False
        return self._refresh_diagonal_terms(self.capacity_over_dt)

    def refresh_capacity(self, capacity_over_dt) -> bool:
        """Replace the last assembly's capacity C/dt (window array [c]) as refresh_diagonal re-adds losses (they too);
        False (nothing done: assemble) when the operator is otherwise stale, the last assembly had no C/dt, or the
        pinned / loss-anchored / C/dt > 0 cells change."""
        if (not self.assembled or self.capacity_over_dt is None
                or (self._operator_dirty and not self._diagonal_only_change)):
            return False
        return self._refresh_diagonal_terms(self.xp.asarray(capacity_over_dt, dtype=self.dtype))

    def _refresh_diagonal_terms(self, capacity_over_dt) -> bool:
        """Body of refresh_diagonal / refresh_capacity with this C/dt (None, the last assembly's or a new array)."""
        dtype = self.dtype
        xp = self.xp
        window_shape = self.window_shape
        diagonal_positions = self.pattern.diagonal_positions
        diagonal_extra = self.extra_diag.copy()   # the sum order of assemble: bit-identical to a full re-assembly
        if capacity_over_dt is not None:
            diagonal_extra += capacity_over_dt
        effective_diagonal = self._conduction_diagonal + diagonal_extra.ravel()
        del diagonal_extra
        fixed = self.fixed_user | (effective_diagonal.reshape(window_shape) <= 0)   # held | pinned (empty rows)
        loss_anchor_cells = self.extra_diag > 0
        changed = xp.any(fixed != (self.free == 0)) | xp.any(loss_anchor_cells != self._loss_anchor_cells)
        if capacity_over_dt is not self.capacity_over_dt:   # a new C/dt: its > 0 cells are anchors too
            changed = changed | xp.any((capacity_over_dt > 0) != (self.capacity_over_dt > 0))
        if bool(changed):
            return False   # the elimination or the anchor check would differ

        free_flat = self.free.ravel()
        solve_diagonal = effective_diagonal * free_flat * free_flat + fixed.ravel().astype(dtype)
        self.A_solve.data[diagonal_positions] = solve_diagonal
        del effective_diagonal, free_flat
        # free rows: A_eff u_fix = its off-diagonal part (unchanged by the diagonal: fixed_values vanish on free cells)
        coupling_to_fixed = self._off_diagonal_product(self.fixed_values)
        rhs_bc = xp.zeros(window_shape, dtype=dtype)   # boundary rhs rebuilt from the face terms (assembly order)
        for face in self.faces:
            cells, _, rhs = self.face_terms[face]
            rhs_bc[cells] += rhs
        self.rhs_drive = rhs_bc + self.extra_rhs
        self.rhs_offset = self.free * (self.rhs_drive - coupling_to_fixed)
        if self._keeps_inverse_diagonal():   # in place (the same quotient): no second diagonal beside the bound one
            if self.inverse_diagonal is None:
                self.inverse_diagonal = 1.0 / solve_diagonal
            else:
                xp.divide(1.0, solve_diagonal, out=self.inverse_diagonal)
        del coupling_to_fixed, rhs_bc, solve_diagonal
        # the replaced C/dt goes before the solver setup: beside steady it then holds only `fixed` (a multigrid setup
        # here is the peak of a refresh; the estimate books it on the kept arrays)
        self.capacity_over_dt = capacity_over_dt
        self._factorize_solver()
        xp.copyto(self.unknown2d, self.fixed_values, where=fixed)
        self.n_diagonal_refreshes += 1
        self.operator_revision += 1
        self.operator_dirty = False
        return True

    def _keeps_inverse_diagonal(self) -> bool:
        """Whether an assembly keeps the Jacobi inverse diagonal: not for a linear solver that ignores the
        preconditioner it is handed (`ignores_preconditioner`: DiffusionDirectSolver, BandedSolver), whose factorize
        then gets None (n values less beside its factor)."""
        return not getattr(self.linear_solver, 'ignores_preconditioner', False)

    def _off_diagonal_product(self, values):
        """(A_eff - diag(A_eff)) values of the last assembly (window-shaped, solve dtype) from its kept face
        conductances, phi-wrap conductance and c_xy quads: A_eff u_fix on the free rows without an A_eff CSR."""
        return off_diagonal_product(values, self.face_conductances, self.wrap_conductance, self.wrap_sign, self.cross)

    def full_operator(self):
        """A_eff of the last assembly (conduction + losses + capacity, rows of fixed cells included) as a new backend
        CSR on the system's pattern, rebuilt from the kept face terms (fv_diffusion_3d.assembled_operator: the values
        the assembly had, the diagonal in assemble's sum order). A transient for rare readers (thermal noise, parity
        checks): the system keeps only A_solve. Raises while operator_dirty."""
        self._require_assembled('full_operator')
        diagonal_extra = self.extra_diag.copy()   # assemble's sum order
        if self.capacity_over_dt is not None:
            diagonal_extra += self.capacity_over_dt
        diagonal = self._conduction_diagonal.reshape(self.window_shape) + diagonal_extra
        del diagonal_extra
        return assembled_operator(self.pattern, diagonal, self.face_conductances, self.wrap_conductance,
                                  self.wrap_sign, self.cross)

    def _factorize_solver(self) -> None:
        """Bind A_solve and the Jacobi diagonal (None: _keeps_inverse_diagonal) to the linear solver; a gpu PCGSolver
        with a CAPTURED_PRECONDITIONERS preconditioner replays its CG check blocks as CUDA graphs."""
        solver = self.linear_solver
        if isinstance(solver, PCGSolver):
            capture = self.backend == 'gpu' and solver.preconditioner in CAPTURED_PRECONDITIONERS
            solver.factorize(self.A_solve, self.inverse_diagonal, capture_blocks=capture)
        else:
            solver.factorize(self.A_solve, self.inverse_diagonal)

    def _check_anchors(self, c_xx, c_yy, fixed, capacity_over_dt, face_terms, c_zz, loss_anchor_cells, defer=True):
        """Anchor check of an assembly: _label_anchors only when the per-cell anchor code differs from the last checked
        one; on the gpu with a PCG solver the comparison waits for the next solve (whose CG syncs right after; defer
        False: now)."""
        xp = self.xp
        zero = self.dtype(0.0)
        code = xp.empty(fixed.shape, dtype=np.uint8)
        _anchor_code(
            c_xx, c_yy, zero if c_zz is None else c_zz, self.fixed_user, fixed, loss_anchor_cells,
            zero if capacity_over_dt is None else capacity_over_dt, code)
        for cells, conductance, _ in face_terms.values():
            code[cells] |= (conductance > 0).astype(np.uint8) << np.uint8(7)
        arguments = (c_xx, c_yy, fixed, capacity_over_dt, face_terms, c_zz, loss_anchor_cells)
        self._pending_anchor_check = None
        cached = self.anchor_signature
        if cached is None or cached.shape != code.shape:   # the first assembly fails early
            self._finish_anchor_check(False, code, arguments)
            return
        unchanged = xp.array_equal(cached, code)
        if defer and self.backend == 'gpu' and isinstance(self.linear_solver, PCGSolver):
            self._pending_anchor_check = (unchanged, code, arguments)
        else:
            self._finish_anchor_check(unchanged, code, arguments)

    def _finish_anchor_check(self, unchanged, code, arguments):
        """Label (raising for a floating region) unless `unchanged` (a device or host bool); then cache `code`. code
        None (a coefficient-only re-assembly, _run_anchor_check): the full check now unless no c > 0 cell moved."""
        if code is None:
            if not bool(unchanged):
                self._check_anchors(*arguments, defer=False)
            return
        if not bool(unchanged):
            self._label_anchors(*arguments)
        self.anchor_signature = code

    def _label_anchors(self, c_xx, c_yy, fixed, capacity_over_dt, face_terms, c_zz, loss_anchor_cells):
        """Raise ValueError when a conducting region (cells joined by non-zero face links) has no anchor (singular
        system); an outer face anchors where its conductance is > 0 (dirichlet, h > 0 robin; never the r = 0 axis), an
        antiperiodic phi wrap closing a loop of links anchors its region (no constant null mode), an azimuthal order
        m != 0 every cell with c_xx > 0."""
        held = self.fixed_user   # a held cell anchors its conducting neighbours, whatever its own coefficient
        xp = self.xp
        # link graph at 2x resolution (cells on even pixels / voxels, face links between them, so a zero face is a cut;
        # a phi wrap adds a last y layer of wrap links, labelled with the last cells, joined to the first below)
        coefficients = (c_xx, c_yy, c_zz) if self.dimensions == 3 else (c_xx, c_yy)
        link_image, conducting, anchors, wrap_links = anchor_link_graph(
            coefficients, fixed, held, face_terms, wrap=bool(self.wrap_sign))
        anchors |= loss_anchor_cells
        if self._azimuthal_factor is not None:   # order m != 0: c_xx m^2 / r^2 anchors (no constant mode)
            anchors |= c_xx > 0
        if capacity_over_dt is not None:
            anchors |= capacity_over_dt > 0
        anchors &= conducting

        cell_pixels = (slice(None, None, 2),) * fixed.ndim
        # default structure: 4- (3D: 6-) connected
        link_labels, n_regions = ndimage_module(self.backend).label(link_image)
        labels = link_labels[cell_pixels]
        n_regions = int(n_regions)
        if n_regions:
            anchored = xp.zeros(n_regions + 1, dtype=xp.bool_)
            anchored[labels[anchors]] = True
            if wrap_links is not None:
                labels_last, labels_first = to_host(xp.stack((labels[:, -1], labels[:, 0])))   # one transfer
                n_regions, n_floating = _join_wrapped_regions(
                    labels_last, labels_first, to_host(wrap_links), to_host(anchored), self.wrap_sign)
            else:
                n_floating = n_regions - int(xp.count_nonzero(anchored[1:]))
            if n_floating:
                raise ValueError(
                    f"{self.label()}: {n_floating} of {n_regions} conducting region(s) touch no "
                    f"{self.anchor_text}, so their {self.unknown_name} is undetermined (singular system). "
                    f"{self.remedy_text}")

    # --- solve ----------------------------------------------------------------

    def build_rhs(self, coupled_source, applied_source):
        """Write the eliminated rhs (returned, flat) and `rhs_full` from two float32 window source densities;
        with a capacity term it reads the previous unknown, so call before solve()."""
        if self.A_solve is None:
            raise RuntimeError('assemble before build_rhs')
        if self.capacity_over_dt is None:
            _source_rhs(
                coupled_source, applied_source, self.cell_area, self.free, self.rhs_offset,
                self.rhs_drive, self.rhs2d, self._rhs_full_buffer)
        else:
            if self.rhs_source is None or self.rhs_source.shape != self.window_shape:
                self.rhs_source = self.xp.empty(self.window_shape, dtype=self.dtype)
            _source_rhs_capacity(
                coupled_source, applied_source, self.cell_area, self.free, self.rhs_offset,
                self.rhs_drive, self.capacity_over_dt, self.unknown2d, self.rhs2d, self._rhs_full_buffer,
                self.rhs_source)
        self.rhs_full = self._rhs_full_buffer
        return self.rhs

    def seed_unknown(self, values_window) -> None:
        """Warm start: write a window-shaped unknown (u - reference) on the free cells of the last assembly; fixed and
        pinned cells keep their values."""
        if self.free is None:
            raise RuntimeError('assemble before seed_unknown')
        values = self.xp.asarray(values_window, dtype=self.dtype)
        if values.shape != self.window_shape:
            raise ValueError(f'{self.label()}: seed must have the window shape {self.window_shape}, got {values.shape}')
        self.xp.copyto(self.unknown2d, values, where=self.free.astype(np.bool_))

    def solution_state(self) -> dict:
        """Host copies of what the post-processing reads beside the assembly (snapshot solutions): the unknown, the
        outer-face rhs terms (values of t change them in place) and which assembly they belong to, with its marks."""
        face_rhs = (None if self.face_terms is None
                    else {face: host_copy(rhs) for face, (_, _, rhs) in self.face_terms.items()})
        marks = (self._operator_dirty, self._diagonal_only_change, self._held_values_only_change,
                 self._coefficients_only_change, self.cross_term_dirty)
        return {'unknown': host_copy(self.unknown), 'face_rhs': face_rhs, 'operator': self.operator_revision,
                'marks': marks}

    def restore_solution(self, state) -> None:
        """Write a solution_state back: the unknown in place; on the operator it was taken on (no assembly or in-place
        refresh since) also its face rhs terms and marks, else the operator is dirtied so the next read or step
        re-assembles from the owner's restored inputs (a read's re-assembly is undone the same way)."""
        write_host_into(self.unknown, state['unknown'])
        if state['operator'] != self.operator_revision or not self.assembled:   # not: released by a failed one
            self.operator_dirty = True
            self.cross_term_dirty = True
            self._pending_anchor_check = None   # the next (full) assembly checks anchors again
            return
        if state['face_rhs'] is not None:
            for face, rhs in state['face_rhs'].items():
                cells, conductance, _ = self.face_terms[face]
                self.face_terms[face] = (cells, conductance, self.xp.array(rhs))   # a new array: never aliased
        (self._operator_dirty, self._diagonal_only_change, self._held_values_only_change,
         self._coefficients_only_change, self.cross_term_dirty) = state['marks']

    def value_state(self) -> dict:
        """Device copies of what value-only refreshes (update_face_value, set_fixed + refresh_held_values), build_rhs
        and solve change on the live assembly, its counters (operator_revision, n_held_refreshes, n_solves: the owner's
        state revision) and the linear solver's last-solve record: restore_value_state puts them back exactly (no
        arithmetic undo, no drift), for a caller solving other held / face values on the same operator in between
        (potential terminal_matrix). ~7 window arrays of the solve dtype. RuntimeError unless the operator is current
        and a rhs was built."""
        if self.operator_dirty or self.face_terms is None or self.rhs_full is None:
            raise RuntimeError(f'{self.label()}: value_state needs a current, solved assembly')
        marks = (self._operator_dirty, self._diagonal_only_change, self._held_values_only_change,
                 self._coefficients_only_change, self.cross_term_dirty)
        return {'unknown': self.unknown.copy(), 'face_terms': dict(self.face_terms),
                'rhs_drive': self.rhs_drive.copy(), 'rhs_offset': self.rhs_offset.copy(),
                'fixed_values': self.fixed_values.copy(), 'fixed_user_values': self.fixed_user_values.copy(),
                'rhs': self.rhs.copy(), 'rhs_full': self._rhs_full_buffer.copy(), 'marks': marks,
                'assemblies': self.n_assemblies,
                'counters': (self.operator_revision, self.n_held_refreshes, self.n_solves),
                'record': solve_record(self.linear_solver)}

    def restore_value_state(self, state) -> None:
        """Write a value_state back (once): the arrays written in place are copied into, the reassigned ones
        (face_terms, rhs_offset, fixed_values) replaced by the state's own copies; marks, counters and record restored.
        RuntimeError (nothing written) when an assembly ran since: the state belongs to an older operator."""
        if self.n_assemblies != state['assemblies'] or not self.assembled:
            raise RuntimeError(f'{self.label()}: the operator was re-assembled since value_state; the live values '
                               'cannot be restored on it')
        xp = self.xp
        for name in ('unknown', 'rhs_drive', 'fixed_user_values', 'rhs'):
            xp.copyto(getattr(self, name), state[name])
        xp.copyto(self._rhs_full_buffer, state['rhs_full'])
        self.rhs_full = self._rhs_full_buffer
        self.face_terms = dict(state['face_terms'])
        self.rhs_offset = state['rhs_offset']
        self.fixed_values = state['fixed_values']
        (self._operator_dirty, self._diagonal_only_change, self._held_values_only_change,
         self._coefficients_only_change, self.cross_term_dirty) = state['marks']
        self.operator_revision, self.n_held_refreshes, self.linear_solver.n_solves = state['counters']
        restore_solve_record(self.linear_solver, state['record'])

    def solve(self) -> None:
        """Jacobi-PCG (linear_solver) on the assembled system from the current unknown; stop reference ||b|| in a
        steady solve, the step's initial residual with a capacity term (implicit Euler: PHY-1)."""
        if self.A_solve is None:
            raise RuntimeError('assemble before solve')
        reference = 'rhs' if self.capacity_over_dt is None else 'initial_residual'
        self._finish_pending_anchors()
        # in place on the unknown (no solution vector, the same arithmetic): w = u - u_fix during the solve, u again
        # after it, also when the solver raises. Nothing may read the unknown inside the solve (a solver callback or
        # pcg check reads only its arguments); a CUDA graph of the CG keys on the unknown's pointer.
        fixed_values = self.fixed_values.ravel()
        unknown = self.unknown
        self.xp.subtract(unknown, fixed_values, out=unknown)
        try:
            self.linear_solver.solve(self.rhs, unknown, reference)
        finally:
            self.xp.add(unknown, fixed_values, out=unknown)

    def solve_change(self, residual):
        """The flat float64 change d with A_solve d = - residual (0 on fixed cells), for an owner's own iteration (heat
        with latent heat). `unknown` and `rhs` are its work arrays: the owner writes the unknown back."""
        if self.A_solve is None:
            raise RuntimeError('assemble before solve_change')
        self._finish_pending_anchors()
        self.rhs[...] = -residual
        unknown = self.unknown
        unknown[...] = 0.0
        self.linear_solver.solve(self.rhs, unknown, 'rhs')
        return unknown.astype(np.float64)

    def _finish_pending_anchors(self) -> None:
        if self._pending_anchor_check is not None:   # its read joins the CG's first sync (rhs norm) right after
            pending, self._pending_anchor_check = self._pending_anchor_check, None
            self._finish_anchor_check(*pending)

    # --- post-processing --------------------------------------------------------

    def _require_assembled(self, caller):
        if self.operator_dirty or self.face_terms is None:
            raise RuntimeError(f"{self.label()}: {caller} reads the last assembly, which is missing or stale "
                               f"(operator_dirty): assemble first")

    def flux_at_centres(self):
        """(flux_x, flux_y) [c u / m] = -c grad u toward +x / +y (polar grids: +r / +angle) at the cell centres:
        axis_flux_at_centres plus the c_xy cross_flux_at_centres; 3D: (flux_x, flux_y, flux_z) [c u / m^2]."""
        axis_flux = self.axis_flux_at_centres()
        cross_flux = self.cross_flux_at_centres()
        if cross_flux is None:
            return axis_flux
        return tuple(axis + cross for axis, cross in zip(axis_flux, cross_flux))

    def cross_flux_at_centres(self):
        """(-c_xy du/dy, -c_xy du/dx) [c u / m] at the cell centres: each conducting quad's coefficient times its
        linear-u gradient, averaged over the cell's quads (equal quarters); 0 in held cells; None without c_xy."""
        self._require_assembled('cross_flux_at_centres')
        cross = self.cross
        if cross is None:
            return None
        xp = self.xp
        dtype = self.dtype
        mean_dx, mean_dy = cross.mean_differences(self.unknown2d)

        def quads_to_cells(quad_values):
            cells = xp.zeros(self.window_shape, dtype=dtype)
            for corner in _QUAD_CORNERS:
                cells[corner] += quad_values
            return cells
        quad_count = quads_to_cells(cross.conducting.astype(dtype))
        counted = (quad_count > 0) & ~self.fixed_user
        divisor = xp.where(counted, quad_count, 1.0)
        flux_x = quads_to_cells(-cross.coefficient * mean_dy / cross.spacing_y)
        flux_y = quads_to_cells(-cross.coefficient * mean_dx / cross.spacing_x)
        return xp.where(counted, flux_x / divisor, 0.0), xp.where(counted, flux_y / divisor, 0.0)

    def axis_flux_at_centres(self):
        """Axis-face part (-c_xx du/dx, -c_yy du/dy) [c u / m]: face flows over face areas averaged to the centres, 0 in
        held cells (their flux: fixed_region_outflow); with c_xy a Neumann face's flow is the TOTAL normal flux, so its
        axis part is that minus the boundary cell's cross flux (exact for linear u); 3D: (flux_x, flux_y, flux_z)
        [c u / m^2]."""
        self._require_assembled('axis_flux_at_centres')
        free = ~self.fixed_user
        fluxes = flux_at_centres(self.unknown2d, self.face_conductances, self.face_terms, self._geometry,
                                 free, self.wrap_conductance, self.wrap_sign)
        cross_flux = self.cross_flux_at_centres() if self.cross is not None else None
        if cross_flux is None:
            return fluxes
        xp = self.xp
        for face, (cells, conductance, _) in self.face_terms.items():   # half of a centre is the outer face's flow
            axis = FACE_AXIS_3D[face]
            neumann = (conductance == 0) & free[cells]
            fluxes[axis][cells] -= xp.where(neumann, 0.5 * cross_flux[axis][cells], 0.0)
        return fluxes

    def dissipation_density(self):
        """Per-cell dissipation [c u^2 / m^2] of the last assembly: interior face g (du)^2 split by half-cell resistance
        (held-free face: all to the free cell; the phi-wrap face g (u_last - s u_first)^2 alike), an outer Dirichlet /
        Robin face's g (u_face - u_cell)^2 (Robin: film included) and a Neumann face's half-cell Q^2 / g_half to its free
        cell, an order m != 0 also azimuthal_diagonal u^2 (twice the phi mean
        of the dissipation of u_m cos(m phi), so its pi-ring integral is the total), c_xy quads by area share."""
        self._require_assembled('dissipation_density')
        if self.dimensions == 3:
            raise NotImplementedError(f"{self.label()}: dissipation_density is 2D only")
        dtype = self.dtype
        xp = self.xp
        unknown = self.unknown2d

        conductance_x, conductance_y = self.face_conductances
        if self._lower_cell_shares is None:
            self._lower_cell_shares = face_lower_shares((self.assembled_c_xx, self.assembled_c_yy), self._geometry,
                                                        self._held_cells)
        lower_share_x, lower_share_y, wrap_last_share = self._lower_cell_shares
        dissipation = xp.zeros(self.window_shape, dtype=dtype)
        face_power_x = conductance_x * (unknown[:-1, :] - unknown[1:, :]) ** 2
        dissipation[:-1, :] += lower_share_x * face_power_x
        dissipation[1:, :] += (1.0 - lower_share_x) * face_power_x
        face_power_y = conductance_y * (unknown[:, :-1] - unknown[:, 1:]) ** 2
        dissipation[:, :-1] += lower_share_y * face_power_y
        dissipation[:, 1:] += (1.0 - lower_share_y) * face_power_y
        if self.wrap_conductance is not None:
            wrap_power = self.wrap_conductance * (unknown[:, -1] - self.wrap_sign * unknown[:, 0]) ** 2
            dissipation[:, -1] += wrap_last_share * wrap_power
            dissipation[:, 0] += (1.0 - wrap_last_share) * wrap_power
        if self.azimuthal_diagonal is not None:   # order m != 0: the azimuthal gradient's c m^2 / r^2 u^2 per cell
            dissipation += self.azimuthal_diagonal * unknown ** 2
        if self.cross is not None:   # c_xy: each quad's 2 c_q (mean x step)(mean y step), the operator's cross energy
            cross = self.cross
            mean_dx, mean_dy = cross.mean_differences(unknown)
            quad_power = 2.0 * cross.coefficient * mean_dx * mean_dy
            free = ~self.fixed_user
            shares = _quad_corner_shares(cross)
            free_shares = [share * free[corner] for share, corner in zip(shares, _QUAD_CORNERS)]
            free_total = sum(free_shares)
            has_free = free_total > 0
            free_divisor = xp.where(has_free, free_total, 1.0)
            for corner, share, free_share in zip(_QUAD_CORNERS, shares, free_shares):
                # area shares of the quad; a held corner's share goes to the free corners (as a held-free face)
                dissipation[corner] += quad_power * xp.where(has_free, free_share / free_divisor, share)

        coefficients = (self.assembled_c_xx, self.assembled_c_yy)
        free = ~self.fixed_user
        for face, (cells, conductance, rhs) in self.face_terms.items():
            # Dirichlet / Robin: flow^2 / conductance (Robin: its film too, so totals are the power at u_external);
            # Neumann (no conductance): the inward flow rhs through the boundary half cell, rhs^2 / (2 c A / w)
            conducting = conductance > 0
            half_cell = boundary_half_cell_conductance(face, coefficients, self._geometry)
            neumann = ~conducting & (half_cell > 0)
            face_power = xp.where(conducting, (conductance * unknown[cells] - rhs) ** 2
                                  / xp.where(conducting, conductance, 1.0), 0.0)
            face_power += xp.where(neumann, rhs * rhs / xp.where(neumann, half_cell, 1.0), 0.0)
            dissipation[cells] += xp.where(free[cells], face_power, 0.0)   # held cells are ideal (no dissipation)
        return dissipation / self.geometric_cell_area   # whole-cell densities: their area integral is the total

    def fixed_region_outflow(self, mask_window) -> float:
        """Flux [c u] leaving the masked cells into the rest of the domain (positive out), minus the sources inside
        them: sum over the mask of (A_eff u - rhs_full), in float64 from the faces crossing the mask edge plus the exact
        row sums (outer faces, losses, capacity), so interior rows' rounding (~eps g_held u each) never enters."""
        if self.rhs_full is None:
            raise RuntimeError(f"{self.label()}: fixed_region_outflow needs a solve first (no rhs built yet)")
        # Off-diagonal entries A_rc = -g_rc from a masked row to an unmasked column: sum A_rc (u_c - u_r) =
        # g (u_r - u_c), per coupled pair from the kept face terms (the assembly's entries: no A_eff CSR is kept)
        edge_outflow, _ = crossing_outflow(self.unknown2d, mask_window, self.face_conductances, self.wrap_conductance,
                                           self.wrap_sign, self.cross)
        unknown = self.unknown.astype(np.float64)

        # Exact row sum of A_eff (interior, cross-term and periodic-wrap parts sum to 0): outer-face conductance + loss
        # + capacity + azimuthal diagonal, + 2 g on both ends of an antiperiodic wrap pair (diagonal g, entry +g).
        row_sum = self.extra_diag.astype(np.float64)
        if self.capacity_over_dt is not None:
            row_sum += self.capacity_over_dt
        if self.azimuthal_diagonal is not None:   # order m != 0 (0 on held cells)
            row_sum += self.azimuthal_diagonal
        for cells, conductance, _ in self.face_terms.values():
            row_sum[cells] += conductance
        if self.wrap_conductance is not None and self.wrap_sign < 0:
            wrap_row_sum = 2.0 * self.wrap_conductance.astype(np.float64)
            row_sum[:, -1] += wrap_row_sum
            row_sum[:, 0] += wrap_row_sum
        own_outflow = row_sum * unknown.reshape(self.window_shape) - self.rhs_full.astype(np.float64)
        return float(edge_outflow + own_outflow[mask_window].sum())

    def face_inward_flux(self, face) -> float:
        """Flux [c u] entering the window through one outer face (positive in), from the last assembly's terms."""
        faces = self.faces
        if face not in faces:
            raise ValueError(f"unknown face {face!r}; expected one of {faces}")
        if self.face_terms is None:
            raise RuntimeError('assemble before face_inward_flux')
        cells, conductance, rhs = self.face_terms[face]
        return float((rhs - conductance * self.unknown2d[cells]).sum())

    def balance_skip_reason(self):
        """Why balance_terms cannot judge the last solve (text), else None."""
        if self.rhs_full is None or self.face_terms is None:
            return 'no solve yet'
        if self.operator_dirty:
            return 'the operator changed after the last solve (coefficients of the solved state)'
        if self.wrap_conductance is not None and self.wrap_sign < 0:
            return 'antiperiodic angle wrap'
        if self.held_wall is not None:
            return 'cut-cell held walls'
        return None

    def balance_terms(self) -> dict:
        """Float64 balance [c u] over the free cells of the last solve (see balance_skip_reason first): source (the
        rhs source the solve used), boundary_inflow (outer faces, held cells, other drive terms of rhs_drive), losses
        (diagonal / surface / radiation), azimuthal (order m != 0 sink), stored (capacity x the step's rise change),
        imbalance = source + boundary_inflow - losses - azimuthal - stored (the free rows' sum of A_eff u - rhs_full:
        solve residual and any non-conservative operator entry), gross (sum of the per-cell / per-entry magnitudes of
        those terms, >= |imbalance|) and noise (the imbalance the solve dtype and tolerance allow: their relative
        precision x the rhs and diagonal x |u| magnitudes that cancel in each row)."""
        xp = self.xp
        f64 = np.float64
        free = self.free.astype(bool)
        unknown_window = self.unknown2d.astype(f64)

        def free_sums(values):
            """(sum, sum of magnitudes) over the free cells."""
            values = xp.where(free, values, 0.0)
            return xp.sum(values), xp.sum(xp.abs(values))

        # free row -> held column entries, from the kept face terms (no A_eff CSR is kept)
        held_outflow, held_gross = crossing_outflow(self.unknown2d, free, self.face_conductances,
                                                    self.wrap_conductance, self.wrap_sign, self.cross)
        drive_cells = self.rhs_drive.astype(f64) - self.extra_rhs.astype(f64)   # per cell: drive - face outflow
        for cells, conductance, _ in self.face_terms.values():
            drive_cells[cells] -= xp.asarray(conductance, dtype=f64) * unknown_window[cells]
        boundary_inflow, boundary_gross = free_sums(drive_cells)
        del drive_cells
        boundary_inflow = boundary_inflow - held_outflow
        boundary_gross = boundary_gross + held_gross
        losses, losses_gross = free_sums(self.extra_diag.astype(f64) * unknown_window - self.extra_rhs.astype(f64))
        if self.azimuthal_diagonal is None:
            azimuthal = azimuthal_gross = 0.0
        else:
            azimuthal, azimuthal_gross = free_sums(
                self.azimuthal_diagonal.astype(f64).reshape(self.window_shape) * unknown_window)
        rhs_full = self.rhs_full.astype(f64)
        source_and_previous = rhs_full - self.rhs_drive.astype(f64)   # per cell: source (+ C/dt u_old)
        if self.capacity_over_dt is None:
            source, source_gross = free_sums(source_and_previous)
            stored = stored_gross = 0.0
        else:   # the source build_rhs wrote (the owner's source arrays may have changed since)
            source_cells = self.rhs_source.astype(f64)
            source, source_gross = free_sums(source_cells)
            stored, stored_gross = free_sums(self.capacity_over_dt.astype(f64) * unknown_window
                                             - (source_and_previous - source_cells))
            del source_cells
        del source_and_previous
        precision = max(float(np.finfo(self.dtype).eps), float(getattr(self.linear_solver, 'tolerance', 0.0) or 0.0))
        _, rhs_magnitude = free_sums(rhs_full)
        del rhs_full
        diagonal = self._conduction_diagonal.reshape(self.window_shape).astype(f64) + self.extra_diag   # of A_eff
        if self.capacity_over_dt is not None:
            diagonal += self.capacity_over_dt
        _, row_magnitude = free_sums(diagonal * unknown_window)   # |A| |u| <= 2 |diag| |u| (M-matrix rows)
        terms = {name: float(value) for name, value in (('source', source), ('boundary_inflow', boundary_inflow),
                                                         ('losses', losses), ('azimuthal', azimuthal),
                                                         ('stored', stored))}
        terms['imbalance'] = (terms['source'] + terms['boundary_inflow'] - terms['losses'] - terms['azimuthal']
                              - terms['stored'])
        terms['gross'] = sum(float(value) for value in (source_gross, boundary_gross, losses_gross, azimuthal_gross,
                                                        stored_gross))
        terms['noise'] = precision * (float(rhs_magnitude) + 2.0 * float(row_magnitude))
        return terms

    def flux_jump_indicator(self, flux=None):
        """S7.7 Kelly eta^2 parts (2, *window) host float64 of the last 2D assembly: normal-flux jumps of flux (default
        flux_at_centres()) over the faces it couples (g > 0, both cells free), 1 / c per cell; outer / wrap faces none."""
        self._require_assembled('flux_jump_indicator')
        if self.dimensions == 3:
            raise NotImplementedError(f"{self.label()}: the flux-jump error indicator is 2D only")
        flux_x, flux_y = self.flux_at_centres() if flux is None else flux
        metric = self.metric   # host float64 face areas and cell widths
        free = ~np.asarray(to_host(self.fixed_user), dtype=bool)
        conductance_x, conductance_y = (np.asarray(to_host(conductance)) for conductance in self.face_conductances)
        coupled_x = (conductance_x > 0) & free[:-1, :] & free[1:, :]
        coupled_y = (conductance_y > 0) & free[:, :-1] & free[:, 1:]
        return face_jump_indicator((to_host(flux_x),), (to_host(flux_y),), coupled_x, coupled_y,
                                   metric.x_length.full(), metric.y_length.full(),
                                   metric.x_face_area.full()[1:-1, :], metric.y_face_area.full()[:, 1:-1],
                                   compliance(to_host(self.assembled_c_xx)), compliance(to_host(self.assembled_c_yy)))


class DiffusionPhysicsBase(PhysicsSolver):
    """Shared wrapper of a DiffusionSystem physics (heat, potential): delegated settings and convergence record, face
    BCs, perimeter flux, probes and the PML edge extension of the unknown."""

    _probe_field = 'u'            # fields attribute a probe records
    _probe_label = 'probe'        # lower-case probe name for messages
    coordinate_grids = GRIDS      # the DiffusionSystem reads the domain's metric (subclasses may narrow it)
    long_step = ONE_LONG_STEP     # transient steps are implicit

    def _init_diffusion(self, domain, bcs, system) -> None:
        """Common constructor state; subclasses call it before their prepare."""
        self.domain = domain
        self.bcs = bcs
        self.system = system
        self.fields = None
        self.probes = []
        # the cut-cell outline part of the applied source density (add_boundary_flux(outline=True)); rescaled by
        # 1 / ratio when insulated-wall volume fractions change cell_area, so its totals stay
        self._outline_source_window = None
        system.volume_fraction_listener = self._volume_fractions_changed

    # --- solver settings and convergence record (the DiffusionSystem holds them) ---

    @property
    def window(self):
        """(slice_x, slice_y) (3D: + slice_z) of the physical window the unknown is solved on."""
        return self.system.window

    @property
    def axisymmetric(self) -> bool:
        """True for whole-ring solves ((r, z), x = r from the window's x_lo edge; (r, theta) on a polar domain); Session
        weights field derived values by ring_angle r (model domains are Cartesian)."""
        return self.system.axisymmetric

    @property
    def azimuthal_order(self) -> int:
        """(r, z) order m (symmetry 2.14): fields, sources and boundary values are amplitudes of cos(m phi)."""
        return self.system.azimuthal_order

    @property
    def ring_angle(self) -> float:
        """Ring angle weight [rad] of axisymmetric totals and Session field derived values: 2 pi, pi at m != 0."""
        return self.system.ring_angle

    precision = _forwarded('system', 'precision')
    tol = _forwarded('system', 'tol', float, _require_positive_tolerance)
    max_iter = _forwarded('system', 'max_iter', int, _require_iteration_limit)
    compute_residual = _forwarded('system', 'compute_residual', bool)
    n_solves = _forwarded('system', 'n_solves')
    last_iters = _forwarded('system', 'last_iters')
    last_converged = _forwarded('system', 'last_converged')
    last_residual = _forwarded('system', 'last_residual', doc=(
        "||b - A x|| of the last solve relative to its stop reference (||b|| steady, the initial residual of an "
        "implicit time step); nan unless compute_residual or unconverged."))
    last_warning = _forwarded('system', 'last_warning',
                              doc="Message of the latest non-converged solve (never cleared), None before one.")
    n_unconverged = _forwarded('system', 'n_unconverged')

    # --- shared API -------------------------------------------------------------

    def _check_face_bc(self, face, bc):
        faces = self.system.faces
        if face not in faces:
            raise ValueError(f"unknown face {face!r}; expected one of {faces}")
        if not isinstance(bc, BCSide):
            raise TypeError(f"bc must be a BCSide, got {type(bc).__name__}")

    def set_face_bc(self, face: str, bc: BCSide) -> None:
        """Set the boundary condition of one outer window face ('x_lo', 'x_hi', 'y_lo', 'y_hi'; 3D also 'z_lo',
        'z_hi')."""
        self._check_face_bc(face, bc)
        setattr(self.bcs, face, bc)
        self.system.operator_dirty = True

    def set_face_value(self, face: str, bc: BCSide) -> None:
        """set_face_bc for a value-only change (a time-dependent feature value): the assembled rhs is updated in place
        (DiffusionSystem.update_face_value), else (no current assembly, other kind / h) the operator is dirtied."""
        self._check_face_bc(face, bc)
        previous = getattr(self.bcs, face)
        setattr(self.bcs, face, bc)
        if self.system.update_face_value(face, previous, bc):
            self._applied_source_changed()   # the rhs changed: a solve-when-dirty physics (potential) re-solves
        else:
            self.system.operator_dirty = True

    def add_boundary_flux(self, weights, value, outline=False) -> None:
        """Add an inward flux `value` through perimeter faces: applied source += value * weights [1/m] (window cells).
        outline=True: weights = drawn outline length / geometric cell area (cut cells, core.cut_cells outline_pieces),
        kept as totals when insulated-wall volume fractions change the cell areas. 3D: weights a BoxValues (BuildContext
        .perimeter_weights; added on its box only when the value is a scalar)."""
        system = self.system
        if isinstance(weights, BoxValues) and not outline:
            flux = system.window_values(value, 'boundary flux value', DTYPE)
            if flux.ndim == 0:
                target, source = weights.window_part(system.window)
                self._applied_source_window[target] += flux * source
                self._applied_source_changed()
                return
        weights_window = system.window_values(weights, 'boundary flux weights', DTYPE)
        if weights_window.ndim == 0:
            raise ValueError("boundary flux weights must be a full-grid array [1/m]")
        flux = system.window_values(value, 'boundary flux value', DTYPE)
        density = flux * weights_window
        if outline:
            if system.volume_fraction is not None:
                density = density / system.xp.asarray(system.volume_fraction, dtype=DTYPE)
            if self._outline_source_window is None:
                self._outline_source_window = system.xp.zeros(system.window_shape, dtype=DTYPE)
            self._outline_source_window += density
        self._applied_source_window += density
        self._applied_source_changed()

    def _volume_fractions_changed(self, ratio) -> None:
        """DiffusionSystem hook: outline flux densities / ratio (new / old volume fractions), so their totals stay."""
        if self._outline_source_window is None:
            return
        rescaled = (self._outline_source_window / ratio).astype(DTYPE)
        self._applied_source_window += rescaled - self._outline_source_window
        self._outline_source_window[...] = rescaled
        self._applied_source_changed()

    def add_probe(self, ix: int, iy: int, iz: int = None) -> FieldProbe:
        """Record the unknown at full-grid cell (ix, iy) (3D: (ix, iy, iz)) whenever step records probes."""
        self.system.require_window_cell(ix, iy, self._probe_label, iz)
        probe = FieldProbe(ix, iy, self._probe_field, iz=iz)
        self.probes.append(probe)
        return probe

    def add_probe_at(self, x: float, y: float, z: float = None) -> FieldProbe:
        """add_probe in the cell containing physical (x, y) [m] (3D: (x, y, z))."""
        position = self._physical_position(x, y, z)
        self.domain.validate_physical_pos(*position, self._probe_label.capitalize())
        return self.add_probe(*self.domain.pos_to_cell(*position))

    def _record_probes(self, time, replace_same_time=False) -> None:
        """Sample every probe at `time` (replace_same_time: overwrite a last sample at that time)."""
        for probe in self.probes:
            probe.record(self.fields, time, replace_same_time=replace_same_time)

    def error_indicator(self):
        """S7.7 mesh refinement hook: Kelly flux-jump eta^2 parts (2, *window), host float64, of the
        shown solution (DiffusionSystem.flux_jump_indicator of _indicator_flux())."""
        return self.system.flux_jump_indicator(self._indicator_flux())

    # --- internals ------------------------------------------------------------

    def _indicator_flux(self):
        """(flux_x, flux_y) window arrays error_indicator jumps; None = the system's flux_at_centres()."""
        return None

    def _physical_position(self, x, y, z):
        """(x, y), or (x, y, z) on a 3D domain; ValueError when z is missing in 3D or given in 2D."""
        if (z is None) != (self.system.dimensions == 2):
            raise ValueError(f"a {self.system.dimensions}D domain takes "
                             f"{'x and y only' if self.system.dimensions == 2 else 'x, y and z'}")
        return (x, y) if z is None else (x, y, z)

    def _set_insulated_wall_locator(self, locator) -> None:
        """Cut cells at curved insulated walls on 2D windows (Cartesian, (r, z), polar, spherical): the system locates
        them at its next assembly from locator.material_index (model.boundary_locator, duck-typed, Domain coordinates);
        None or 3D keep the staircase."""
        system = self.system
        if locator is not None and system.dimensions == 2:
            system.set_insulated_wall_test(locator.material_index)

    def _bind_window(self, unknown_full):
        """Edge-extension copies of the full-grid unknown into the PML ring; returns the window (x_range, y_range)
        (3D: the copies of edge_extension_views_3d, returns None)."""
        if self.system.dimensions == 3:
            self._pml_copies = edge_extension_views_3d(unknown_full, self.system.window)
            return None
        window_x, window_y = self.system.window
        x_range, y_range = (window_x.start, window_x.stop), (window_y.start, window_y.stop)
        self._pml_copies = edge_extension_views(unknown_full, x_range, y_range)
        return x_range, y_range

    def _applied_source_changed(self) -> None:
        """Hook after the applied source window changed (potential marks its rhs dirty)."""

    def _extend_into_pml(self):
        xp = self.system.xp
        for destination, source in self._pml_copies:
            xp.copyto(destination, source)
