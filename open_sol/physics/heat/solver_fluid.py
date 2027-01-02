"""Heat transfer in fluids (physics type heat_fluid): HeatPhysics plus the implicit convection rho cp u . grad T of a
given cell velocity (the velocity feature or the fluid_heat_fluid_velocity coupling), stabilised by exponential fitting
(Scharfetter-Gummel / Allen-Southwell face fluxes, exact for 1D constant coefficients) or first-order upwinding.

The convection rows join the diffusion system's eliminated operator inside the linear solver
(`ConvectionDirectSolver`, host SuperLU of the nonsymmetric sum): the DiffusionSystem keeps assembling, eliminating,
refreshing and anchoring the symmetric conduction part as for heat, so every heat feature works unchanged."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...solvers.diffusion_direct import DiffusionDirectSolver
from ...solvers.sparse_direct import SparseDirectSolver
from .boundaries import HeatBoundaryConfig
from .solver import HeatPhysics, _CellStep

STABILIZATIONS = ('exponential_fitting', 'upwind')
_AXES = 'xyz'
_SMALL_PECLET = 1e-6   # |Pe| below which B(Pe) takes its series 1 - Pe / 2 + Pe^2 / 12 (expm1 loses digits there)


def bernoulli(peclet):
    """B(Pe) = Pe / (e^Pe - 1) (float64 array), B(0) = 1: B -> 0 for Pe -> +inf, B ~ -Pe for Pe -> -inf."""
    peclet = np.asarray(peclet, dtype=np.float64)
    result = np.empty_like(peclet)
    small = np.abs(peclet) < _SMALL_PECLET
    result[small] = 1.0 - 0.5 * peclet[small] + peclet[small] ** 2 / 12.0
    large = ~small
    with np.errstate(over='ignore'):
        result[large] = peclet[large] / np.expm1(peclet[large])
    return result


def face_coefficient(outflow, conductance, stabilization):
    """Total coupling a of a cell to its neighbour across a face (conduction + advective-form convection: the face
    adds a (T_P - T_N) to row P), outflow F = rho cp u_n A [W/K] out of the cell, conductance D = k A / d [W/K]:
    exponential_fitting a = D B(F / D) (D = 0: the upwind limit max(-F, 0)), upwind a = D + max(-F, 0)."""
    inflow = np.maximum(-outflow, 0.0)
    if stabilization == 'upwind':
        return conductance + inflow
    if stabilization != 'exponential_fitting':
        raise ValueError(f"stabilization must be one of {', '.join(STABILIZATIONS)}, got {stabilization!r}")
    result = inflow.copy()
    conducting = conductance > 0.0
    result[conducting] = conductance[conducting] * bernoulli(outflow[conducting] / conductance[conducting])
    return result


def _along(axis, dimensions, start, stop):
    return tuple(slice(start, stop) if other == axis else slice(None) for other in range(dimensions))


def _face_areas(widths, axis):
    """Window array of the face area [m per m of depth in 2D; m^2 in 3D] normal to `axis` of every cell."""
    shape = tuple(width.size for width in widths)
    area = np.ones(shape)
    for other, width in enumerate(widths):
        if other != axis:
            area = area * width.reshape(tuple(-1 if index == other else 1 for index in range(len(widths))))
    return area


def convection_rows(velocity, capacity, conductivity, widths, flowing, held, dirichlet, stabilization):
    """(C, drive): the convection part of the window rows as a host float64 CSR (n x n, flat window order) and its
    rhs drive (n,) [W] on the rise, so that the heat rows with convection read (A + C) theta = b + drive.
    velocity / conductivity: per axis window float64 arrays [m/s], [W/(m K)]; capacity rho cp [J/(m^3 K)]; widths: per
    axis cell widths [m]; flowing: cells that carry convection (bool); held: held cells (ideal: a face to one has the
    free side's half-cell conductance); dirichlet: {(axis, side 0 / 1): (face rise theta_b [K], conductance factor)}.
    Interior faces between flowing cells: F = mean rho cp x mean u_n x A, D the series half-cell conductances, each row
    adds (a(F_out, D) - D)(theta_P - theta_N) (advective form: zero for uniform T whatever div u). Outer faces of a
    flowing cell with a held temperature: the same with D = 2 k A / w x factor toward theta_b; other outer faces and
    faces to non-flowing cells carry no convection (zero-gradient outflow, inflow at the cell's own T)."""
    import scipy.sparse
    dimensions = len(widths)
    shape = tuple(width.size for width in widths)
    index = np.arange(int(np.prod(shape))).reshape(shape)
    rows, columns, values = [], [], []
    drive = np.zeros(shape)
    for axis in range(dimensions):
        width = widths[axis].reshape(tuple(-1 if other == axis else 1 for other in range(dimensions)))
        area = _face_areas(widths, axis)
        half = conductivity[axis] * area / (0.5 * width)   # half-cell conductance of each cell toward its faces
        lower, upper = _along(axis, dimensions, 0, -1), _along(axis, dimensions, 1, None)
        active = flowing[lower] & flowing[upper]
        outflow = np.where(active, 0.5 * (capacity[lower] + capacity[upper]) * 0.5
                           * (velocity[axis][lower] + velocity[axis][upper]) * area[lower], 0.0)
        half_lower, half_upper = half[lower], half[upper]
        total = half_lower + half_upper
        series = np.where(total > 0.0, half_lower * half_upper / np.where(total > 0.0, total, 1.0), 0.0)
        conductance = np.where(held[lower], half_upper, np.where(held[upper], half_lower, series))
        for sign, own, other in ((1.0, lower, upper), (-1.0, upper, lower)):
            extra = np.where(active, face_coefficient(sign * outflow, conductance, stabilization) - conductance, 0.0)
            keep = extra != 0.0
            own_index, other_index = index[own][keep], index[other][keep]
            rows.extend((own_index, own_index))
            columns.extend((own_index, other_index))
            values.extend((extra[keep], -extra[keep]))
        for side, (start, stop) in enumerate(((0, 1), (-1, None))):
            if (axis, side) not in dirichlet:
                continue
            face_rise, factor = dirichlet[(axis, side)]
            cells = _along(axis, dimensions, start, stop)
            outward = (1.0 if side else -1.0) * velocity[axis][cells]
            edge_width = float(widths[axis][-1 if side else 0])
            boundary = factor * 2.0 * conductivity[axis][cells] * area[cells] / edge_width
            outflow = np.where(flowing[cells] & ~held[cells], capacity[cells] * outward * area[cells], 0.0)
            extra = np.where(outflow != 0.0, face_coefficient(outflow, boundary, stabilization) - boundary, 0.0)
            keep = extra != 0.0
            own_index = index[cells][keep]
            rows.append(own_index)
            columns.append(own_index)
            values.append(extra[keep])
            drive[cells] += extra * face_rise
    size = index.size
    if rows:
        operator = scipy.sparse.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(size, size))
    else:
        operator = scipy.sparse.csr_matrix((size, size))
    operator.sum_duplicates()
    return operator, drive.reshape(-1)


def velocity_slot_parts(xp, array, n_axes, cell_shape, name) -> tuple:
    """(n_axes float32 velocity components, bool flowing cells) of a 'velocity' slot value: one (n_axes + 1,
    *cell_shape) array (the fluid_heat_fluid_velocity buffer: components, then a 0 / 1 row; a relaxed stationary loop
    mixes it, so > 0.5 is flowing). ValueError naming the physics for any other shape."""
    value = xp.asarray(array, dtype=DTYPE)
    expected = (n_axes + 1,) + tuple(cell_shape)
    if tuple(value.shape) != expected:
        raise ValueError(f"heat_fluid '{name}': the velocity slot takes one {expected} array (u per axis, then 1 on "
                         f'the flowing cells), got shape {tuple(value.shape)}')
    return value[:n_axes], value[n_axes] > DTYPE(0.5)


class ConvectionDirectSolver(DiffusionDirectSolver):
    """The DiffusionSystem's linear solver of heat_fluid: host SuperLU of A_solve + D_free C D_free (C the owner's
    convection rows, held / pinned rows and columns dropped as in the elimination), the rhs corrected by
    D_free (drive - C u_fix). Factorised lazily at the first solve after each factorize: the DiffusionSystem keeps the
    free mask and held values of an assembly only after binding its operator."""

    def __init__(self, backend):
        super().__init__(SparseDirectSolver('scipy_splu', backend=backend))
        self.physics = None            # the HeatFluidPhysics, set right after its HeatPhysics construction
        self.positive_definite = False
        self._pending = None           # host A_solve awaiting its convection rows
        self.convection = None         # host CSR D_free C D_free of the bound operator (rows: built when first read)
        self.correction = None         # backend flat rhs correction of it
        self.solves_change = False     # a solve for a change of T: no rhs correction
        self.n_convection_builds = 0   # convection operators built (work counter)

    def factorize(self, operator, preconditioner=None, n_unknowns=None) -> None:
        self.symmetric_known = False   # the DiffusionSystem vouches for A_solve only
        self._pending = operator if isinstance(operator.data, np.ndarray) else operator.get()
        self.convection = self.correction = None

    def rows(self) -> tuple:
        """(convection, correction) of the bound operator."""
        if self.convection is None:
            self.convection, self.correction = self.physics.eliminated_convection()
            self.n_convection_builds += 1
        return self.convection, self.correction

    def solve(self, rhs, solution, reference=None) -> None:
        convection, correction = self.rows()
        if self._pending is not None:
            self._factorize_superlu((self._pending + convection).tocsr())
            self._pending = None
        super().solve(rhs if self.solves_change else rhs + correction, solution, reference)

    def work_counters(self) -> dict:
        return dict(super().work_counters(), convection_builds=self.n_convection_builds)


class _FlowingCellStep(_CellStep):
    """_CellStep with the convection rows (unsymmetric, each of them of positive diagonal and sum >= 0)."""

    def __init__(self, physics, cells, start_rise, time_step):
        super().__init__(physics, cells, start_rise, time_step)
        xp = physics.xp
        self.convection, self.correction = physics.system.linear_solver.rows()
        self.fixed_values = physics.system.fixed_values.reshape(-1)
        self.row_sums = self.row_sums + 2.0 * xp.asarray(self.convection.diagonal())

    def residual(self, values):
        moving = np.asarray(to_host(values - self.fixed_values), dtype=np.float64)   # C has no fixed columns
        return (super().residual(values) + self.physics.xp.asarray(self.convection @ moving)
                - self.correction.astype(np.float64))


class HeatFluidPhysics(HeatPhysics):
    """HeatPhysics with convection by a cell velocity (planar Cartesian 2D or Cartesian 3D tensor windows): velocity
    per axis (full grid float32) and the flowing cells (velocity given there and rho cp > 0) from the velocity feature
    (set_velocity) or the 'velocity' slot (fluid_heat_fluid_velocity); any change re-assembles. Solved in float64 by
    host SuperLU (ConvectionDirectSolver). The heat balance record is skipped (the advective form conserves energy only
    to the discrete divergence of u)."""

    name = 'heat_fluid'
    solves_every_step = True
    storage_materials = frozenset()   # the flow carries rho cp T in the steady state too

    def __init__(self, domain, bcs: HeatBoundaryConfig = None, T0: float = 293.15, time_mode: str = 'stationary',
                 time_step: float = math.inf, stabilization: str = 'exponential_fitting'):
        if stabilization not in STABILIZATIONS:
            raise ValueError(f"stabilization must be one of {', '.join(STABILIZATIONS)}, got {stabilization!r}")
        self.stabilization = stabilization
        self.velocity = None      # per axis full-grid float32 [m/s] (prepare)
        self.velocity_given = None   # full-grid bool: cells whose velocity a feature or the coupling set
        solver = ConvectionDirectSolver(domain.backend.name)
        super().__init__(domain, bcs=bcs, T0=T0, time_mode=time_mode, time_step=time_step,
                         linear_solver=solver)
        solver.physics = self
        system = self.system
        if system.dimensions == 2 and not system.metric.cartesian_planar:
            raise ValueError(f"heat_fluid '{self.name}': convection needs a planar Cartesian 2D or a Cartesian 3D "
                             'window (no axisymmetric or polar grids)')
        if system.dimensions == 3 and system.metric_3d.coordinates.polar:
            raise ValueError(f"heat_fluid '{self.name}': convection needs Cartesian 3D coordinates, not a cylindrical "
                             'sector')

    def prepare(self, domain) -> None:
        """HeatPhysics.prepare, then the zero velocity arrays (kept across a re-prepare of the same grid)."""
        super().prepare(domain)
        grid_shape = tuple(domain.materials.shape)
        if self.velocity is None or self.velocity[0].shape != grid_shape:
            self.velocity = [self.xp.zeros(grid_shape, dtype=DTYPE) for _ in grid_shape]
            self.velocity_given = self.xp.zeros(grid_shape, dtype=np.bool_)

    def set_velocity(self, mask, components) -> None:
        """Velocity [m/s] on the full-grid bool mask: components per axis (scalar, full-grid array, 3D (nx, ny, 1)
        layer or BoxValues, as heat_source Q); a later call wins on its cells."""
        system = self.system
        if len(components) != len(self.velocity):
            raise ValueError(f"heat_fluid '{self.name}': {len(self.velocity)} velocity components needed, got "
                             f'{len(components)}')
        mask_window = system.window_mask(mask, 'velocity')
        window = system.window
        for axis, value in enumerate(components):
            system.copy_masked(self.velocity[axis][window], mask_window, value, f'velocity u_{_AXES[axis]}')
        self.velocity_given[window] |= mask_window
        self.system.operator_dirty = True

    def add_contact_layer(self, masks, h) -> int:
        """Refused: convection_rows fits its face fluxes to the conductance of the two half cells alone."""
        raise NotImplementedError(f"heat_fluid '{self.name}': contact layers are available in heat only (the "
                                  'convection scheme does not include their resistance)')

    @property
    def velocity_axes(self) -> int:
        """Velocity components the 'velocity' slot takes (2 planar, 3 in 3D)."""
        return self.system.dimensions

    def inject_source(self, name: str, array) -> None:
        """'velocity': one (n_axes + 1, *full grid) array (u per axis [m/s], then > 0.5 on the cells carrying them:
        velocity_slot_parts) replaces the velocity and the flowing cells everywhere; 'volumetric_power' as heat."""
        if name != 'velocity':
            super().inject_source(name, array)
            return
        xp = self.xp
        components, given = velocity_slot_parts(xp, array, self.velocity_axes, self.velocity[0].shape, self.name)
        for axis, value in enumerate(components):
            xp.copyto(self.velocity[axis], value, casting='same_kind')
        xp.copyto(self.velocity_given, given)
        self.system.operator_dirty = True

    def eliminated_convection(self) -> tuple:
        """(D_free C D_free host CSR, backend flat rhs correction D_free (drive - C u_fix)) of the current assembly
        (ConvectionDirectSolver)."""
        import scipy.sparse
        system = self.system
        window = system.window
        materials = self.domain.materials
        widths = [np.diff(np.asarray(edges, dtype=np.float64)[axis_window.start:axis_window.stop + 1])
                  for edges, axis_window in zip(self.domain.cell_edges(), window)]
        names = ('k_xx', 'k_yy', 'k_zz')[:system.dimensions]
        conductivity = [np.asarray(to_host(getattr(materials, name)[window]), dtype=np.float64) for name in names]
        capacity = (np.asarray(to_host(materials.rho[window]), dtype=np.float64)
                    * np.asarray(to_host(materials.cp[window]), dtype=np.float64))
        velocity = [np.asarray(to_host(component[window]), dtype=np.float64) for component in self.velocity]
        flowing = np.asarray(to_host(self.velocity_given[window]), dtype=bool) & (capacity > 0.0)
        held = np.asarray(to_host(system.fixed_user), dtype=bool)
        dirichlet = {}
        for face in system.faces:
            side_bc = getattr(self.bcs, face)
            if side_bc.kind == 'dirichlet':
                dirichlet[(_AXES.index(face[0]), int(face.endswith('hi')))] = (side_bc.value - self.T0,
                                                                              side_bc.conductance_factor)
        operator, drive = convection_rows(velocity, capacity, conductivity, widths, flowing, held, dirichlet,
                                          self.stabilization)
        free = np.asarray(to_host(system.free), dtype=np.float64).reshape(-1)
        fixed_values = np.asarray(to_host(system.fixed_values), dtype=np.float64).reshape(-1)
        scale = scipy.sparse.diags(free)
        correction = free * (drive - operator @ fixed_values)
        return (scale @ operator @ scale).tocsr(), self.xp.asarray(correction, dtype=system.dtype)

    def _phase_operator(self, cells, start_rise, time_step):
        return _FlowingCellStep(self, cells, start_rise, time_step)

    def _solve_change(self, residual):
        solver = self.system.linear_solver
        solver.solves_change = True
        try:
            return super()._solve_change(residual)
        finally:
            solver.solves_change = False

    def cell_peclet(self) -> float:
        """Largest cell Peclet number rho cp |u| w / k over the flowing cells (host float64; 0 without flow)."""
        window = self.system.window
        materials = self.domain.materials
        names = ('k_xx', 'k_yy', 'k_zz')
        largest = 0.0
        given = np.asarray(to_host(self.velocity_given[window]), dtype=bool)
        capacity = (np.asarray(to_host(materials.rho[window]), dtype=np.float64)
                    * np.asarray(to_host(materials.cp[window]), dtype=np.float64))
        for axis, (edges, axis_window) in enumerate(zip(self.domain.cell_edges(), window)):
            width = np.diff(np.asarray(edges, dtype=np.float64)[axis_window.start:axis_window.stop + 1])
            width = width.reshape(tuple(-1 if other == axis else 1 for other in range(len(window))))
            conductivity = np.asarray(to_host(getattr(materials, names[axis])[window]), dtype=np.float64)
            speed = np.abs(np.asarray(to_host(self.velocity[axis][window]), dtype=np.float64))
            peclet = np.where(given & (conductivity > 0.0), capacity * speed * width
                              / np.where(conductivity > 0.0, conductivity, 1.0), 0.0)
            largest = max(largest, float(np.max(peclet)) if peclet.size else 0.0)
        return largest

    def conservation_records(self):
        return [{'check': 'heat_balance', 'skipped': 'heat_fluid: the advective-form convection conserves energy '
                                                    'only to the discrete divergence of the velocity'}]

    def work_counters(self) -> dict:
        return self.system.linear_solver.work_counters()

    def solve_summary(self) -> str:
        return (f'convection-diffusion ({self.stabilization}, host SuperLU), largest cell Peclet number '
                f'{self.cell_peclet():.3g}')
