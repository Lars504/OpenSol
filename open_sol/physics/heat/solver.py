"""HeatPhysics: anisotropic heat conduction (planar, axisymmetric, polar / spherical or 3D), steady or implicit-Euler
transient, on core.fv_diffusion's DiffusionSystem."""
import math

import numpy as np

from ...core.backend import array_module_of, cp, to_host
from ...core.box_values import BoxValues
from ...core.constants import DTYPE, STEFAN_BOLTZMANN
from ...core.cut_cells import locate_held_edges
from ...core.fv_adjoint import DiffusionDesignMixin
from ...core.fv_diffusion import DiffusionPhysicsBase, DiffusionSystem, host_copies, write_host_copies
from ...core.kernels import twin
from ...solvers.line_block import LineBlockSolver
from ...solvers.sparse_direct import SparseDirectSolver

from .fields import TemperatureField2D, TemperatureField3D, heat_state
from .boundaries import HeatBoundaryConfig
from ..em.index_reference import record_reference_index
from .materials import THERMAL_SCHEMA
from .renderer import HeatRenderer
from .thermal_noise import HarmonicHeatOperator, HarmonicParticleOperator, solve_noise_monitor


# MaterialGrid arrays the assembled conduction operator depends on (k_zz only on a 3D domain); rho / cp enter only the
# transient capacity term, replaced by DiffusionSystem.refresh_capacity (steady heat never reads them).
_OPERATOR_MATERIALS = frozenset({'k_xx', 'k_yy', 'k_zz', 'k_xy'})
CAPACITY_MATERIALS = frozenset({'rho', 'cp'})

# Anchor message parts of the singular-system check (FV DiffusionSystem and the FEM systems: solver_fem).
ANCHOR_TEXT = 'temperature / convection {boundary}, fixed-temperature {held} or volumetric loss'
REMEDY_TEXT = 'Anchor every conducting region, or solve in transient mode with rho and cp set there.'
# Surface-to-ambient radiation (Newton-linearised at the radiating cells' T): re-linearisations of a steady solve, and
# its convergence = the largest change of a radiating cell's T between two linearisations over the largest T
RADIATION_MAX_ITERATIONS = 50
RADIATION_TOLERANCE = 1e-7


# Rules HeatPhysics and solver_fem.FEMHeatMixin (triangles, tetrahedra) share.
def check_time_settings(time_mode, time_step) -> None:
    """ValueError unless time_mode is 'stationary' / 'transient' and a transient time_step is finite and > 0."""
    if time_mode not in ('stationary', 'transient'):
        raise ValueError(f"time_mode must be 'stationary' or 'transient', got {time_mode!r}")
    if time_mode == 'transient' and not (math.isfinite(time_step) and time_step > 0.0):
        raise ValueError(f'transient heat needs a finite time_step > 0, got {time_step}')


def check_radiation(name, emissivity, ambient_temperature) -> None:
    """ValueError unless 0 <= emissivity <= 1 and T_amb > 0 K."""
    if not (0.0 <= emissivity <= 1.0 and ambient_temperature > 0.0):
        raise ValueError(f"heat '{name}': radiation needs 0 <= emissivity <= 1 and T_amb > 0 K, got "
                         f'{emissivity}, {ambient_temperature}')


def radiation_linearisation(temperature, coefficient, ambient_temperature) -> tuple:
    """(slope g, loss q_k) of c (T^4 - T_amb^4) ~ q_k + g (T - T_k) at T_k (c = eps sigma): Newton g = 4 c T_k^3 where
    T_k > 0, else the secant through T_amb from T_k clamped to 0 K (g = c T_amb^3), so g > 0 after an overshoot."""
    xp = array_module_of(temperature)
    cube = temperature * temperature * temperature
    secant_slope = coefficient * ambient_temperature ** 3
    positive = temperature > 0.0
    return (xp.where(positive, 4.0 * coefficient * cube, secant_slope),
            xp.where(positive, coefficient * (cube * temperature - ambient_temperature ** 4),
                     secant_slope * (temperature - ambient_temperature)))


def check_radiating_temperature(name, coldest, radiating) -> None:
    """RuntimeError when a solved temperature on radiating cells / boundaries is <= 0 K or NaN."""
    if not coldest > 0.0:
        raise RuntimeError(f"heat '{name}': the temperature on radiating {radiating} reached {coldest:.4g} K, but "
                           'radiation eps sigma (T^4 - T_amb^4) needs T > 0 K: a heat sink larger than conduction and '
                           'radiation can supply, or a transient time_step too long for the cooling')


def radiation_unconverged(name, iterations, radiating) -> str:
    """The runtime warning of a steady radiation loop that did not settle in `iterations` solves."""
    return (f"heat '{name}': the radiation re-linearisation did not converge in {iterations} solves (largest "
            f'relative temperature change on radiating {radiating} above {RADIATION_TOLERANCE:g}); the last solve is '
            'kept')

def _rise_to_temperature_host(rise, reference_temperature, temperature):
    """numpy twin of _rise_to_temperature (float64 sum, float32 result)."""
    np.copyto(temperature, (reference_temperature + rise.astype(np.float64)).astype(DTYPE))


def _temperature_to_rise_host(temperature, reference_temperature, rise):
    """numpy twin of _temperature_to_rise."""
    np.copyto(rise, (temperature.astype(np.float64) - reference_temperature).astype(rise.dtype))


_rise_to_temperature = twin('heat.rise_to_temperature', cp.ElementwiseKernel(
    'T rise, float64 reference_temperature',
    'float32 temperature',
    'temperature = (float)(reference_temperature + (double)rise)',
    'heat_rise_to_temperature'), _rise_to_temperature_host)

_temperature_to_rise = twin('heat.temperature_to_rise', cp.ElementwiseKernel(
    'float32 temperature, float64 reference_temperature',
    'T rise',
    'rise = (T)((double)temperature - reference_temperature)',
    'heat_temperature_to_rise'), _temperature_to_rise_host)


class HeatPhysics(DiffusionDesignMixin, DiffusionPhysicsBase):
    """Anisotropic heat conduction on the physical window (2D planar, axisymmetric (r, z) with x = r, polar (r, phi) /
    spherical (r, theta) on a polar Domain, or 3D on a Domain3D): steady or implicit-Euler transient, a DiffusionSystem
    (`system`) solving the rise T - T0 by its linear_solver (None: Jacobi-PCG; models: the 'linear' role,
    model.definition_helpers.CG_DIFFUSION_LINEAR_ROLE) (T float32, edge-extended into the PML after each solve); (r, z)
    azimuthal_order m != 0: the rise is the amplitude of (T - T0) cos(m phi). Optimization study (2D steady):
    core.fv_adjoint.DiffusionDesignMixin designs k_xx / k_yy."""

    name = "heat"
    objective_unit = 'K'   # adjoint objectives: mean T or the p-norm rise
    material_schema = THERMAL_SCHEMA
    conformal_locator = None   # model.boundary_locator.GeometryLocator of set_conformal_boundaries (cut-cell held edges)
    solves_every_step = True   # no dirty check: the runner warns when a steady heat solve runs at (nearly) every tick
    _probe_field = 'T'
    _probe_label = 'temperature probe'

    def __init__(self, domain, bcs: HeatBoundaryConfig = None,
                 T0: float = 293.15, tol: float = 1e-8, max_iter: int = 5000,
                 compute_residual: bool = False,
                 precision: str = 'float64', time_mode: str = 'stationary',
                 time_step: float = math.inf, axisymmetric: bool = False, require_anchor: bool = True,
                 linear_solver=None, shifted_solver=None, azimuthal_order: int = 0):
        if bcs is not None and not isinstance(bcs, HeatBoundaryConfig):
            raise TypeError(f"bcs must be a HeatBoundaryConfig, got {type(bcs).__name__}")
        check_time_settings(time_mode, time_step)
        # precision, tol and max_iter are validated by the DiffusionSystem below (a linear_solver replaces them)

        system = DiffusionSystem(
            domain, precision, float(tol), int(max_iter),
            label=lambda: f"heat '{self.name}'", unknown_name='temperature',
            anchor_text=ANCHOR_TEXT.format(boundary='boundary', held='cell'), remedy_text=REMEDY_TEXT,
            compute_residual=compute_residual,
            axisymmetric=axisymmetric, linear_solver=linear_solver, azimuthal_order=azimuthal_order)
        system.require_anchors = bool(require_anchor)   # False only for the thermal noise solve (never CG-solved)
        self._init_diffusion(domain, bcs if bcs is not None else HeatBoundaryConfig(), system)
        self.T0 = float(T0)
        self.time_mode = time_mode
        self.time_step = float(time_step)
        self.time = 0.0
        self.noise_monitors = []        # thermal_noise.ThermalNoiseMonitor of the thermorefractive / particle noise
        # 'shifted' solver of the noise shifts: solvers.sparse_direct (host SuperLU each; None = a private one) or a
        # solvers.line_block.LineBlockSolver shared by every noise operator
        self.shifted_solver = shifted_solver
        # radiation terms: [flat window cells, radiating area, eps sigma, T_amb, applied conductance, applied drive,
        # T of the linearisation] (device arrays of the system dtype; float64 values)
        self._radiation = []
        self.radiation_iterations = 0   # steady re-linearisations solved (work counter)
        self.runtime_warnings = []      # append-only study log (an unconverged radiation loop)
        self._init_design()

        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the thermal schema, allocate the system and the T window views, record the thermo-optic
        reference indices (again at finalize: Simulation.run's first call or the build); assembly is deferred."""
        self.domain = domain
        materials = domain.materials
        materials.add_properties(self.material_schema)
        record_reference_index(materials)

        grid_shape = tuple(materials.shape)
        self.xp = domain.xp   # numpy (cpu backend) or cupy
        if self.fields is None or self.fields.T.shape != grid_shape:
            field_class = TemperatureField3D if len(grid_shape) == 3 else TemperatureField2D
            self.fields = field_class(*grid_shape, T0=self.T0, xp=self.xp)

        self.system.prepare(domain)
        window = self.system.window
        self._T_window = self.fields.T[window]
        self._Q_window = self.fields.Q[window]
        self._applied_source_window = self.fields.Q_ext[window]
        self._bind_window(self.fields.T)
        self._T0_device = self.xp.asarray(self.T0, dtype=DTYPE)

        self._assembled_time_step = None
        self._capacity_stale = False   # rho / cp changed since the last assembly (only a transient step reads them)
        self._theta_stale = True

    def finalize(self) -> None:
        """Re-record the thermo-optic reference indices (n0_zz, plus n0_xx / n0_yy when eps_xx / eps_yy exist) from
        the current (unheated) permittivity and assemble (fails early on singular setups)."""
        record_reference_index(self.domain.materials)
        self.rebuild_operator()

    def materials_changed(self, names) -> None:
        """Call after writing k_* / rho / cp arrays directly (else the next step solves with the old operator): k marks
        the operator for re-assembly, rho / cp only the transient capacity C/dt (rebuild_operator re-assembles now)."""
        names = set(names)
        if _OPERATOR_MATERIALS & names:
            # values only (k(T)): the re-assembly tests the c > 0 pattern instead of the full anchor check
            self.system.mark_coefficients_changed()
        if CAPACITY_MATERIALS & names:
            self._capacity_stale = True
        if 'k_xy' in names:
            self.system.cross_term_dirty = True   # kxy_active re-decided at the next assembly

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Steady solve, or (transient mode, finite dt) one implicit-Euler step over [t, t + dt]: T, `time` and the
        probe samples then belong to t + dt (the runner steps an every > 1 transient solver at its window's end, so
        that is the runner time)."""
        t = 0.0 if t is None else float(t)
        transient = (self.time_mode == 'transient' and dt is not None and math.isfinite(dt))
        solve_time_step = float(dt) if transient else math.inf
        if not solve_time_step > 0.0:
            raise ValueError(f"heat '{self.name}': transient step needs dt > 0, got {dt}")

        system = self.system
        capacity_changed = transient and (self._capacity_stale or solve_time_step != self._assembled_time_step)
        # only rho / cp or the step length changed: replace C/dt (False: no transient assembly yet, or the cells it
        # pins / anchors changed)
        if (capacity_changed and not system.operator_dirty
                and system.refresh_capacity(self._capacity_over_dt(solve_time_step))):
            self._assembled_time_step = solve_time_step
            self._capacity_stale = False
        # radiation: Newton-linearised at the current T (transient: lagged one step); steady: re-linearised and
        # re-solved until the radiating cells' T settles (the settled linearisation is not written: the system stays
        # the solved one, so heat_balance can judge it)
        iterations = RADIATION_MAX_ITERATIONS if (self._radiation and not transient) else 1
        for iteration in range(iterations):
            if self._radiation:
                change, coldest = self._linearise_radiation(keep_settled=iteration > 0)
                settled = iteration > 0 and change <= RADIATION_TOLERANCE
                if transient or settled:   # the T of the last step / the settled solve
                    check_radiating_temperature(self.name, coldest, 'cells')
                if settled:
                    break
                if iteration:
                    self.radiation_iterations += 1
            if (self._radiation and system.operator_dirty and solve_time_step == self._assembled_time_step
                    and not (transient and self._capacity_stale)):
                system.refresh_diagonal()   # only the losses changed: no re-assembly when it succeeds
            if (system.operator_dirty or solve_time_step != self._assembled_time_step
                    or (transient and self._capacity_stale)):
                self._assemble(solve_time_step)   # also resyncs a stale rise from T
            system.build_rhs(self._Q_window, self._applied_source_window)
            system.solve()
        else:
            if iterations > 1:
                self.runtime_warnings.append(radiation_unconverged(self.name, iterations, 'cells'))
        _rise_to_temperature(system.unknown2d, self.T0, self._T_window)
        self._extend_into_pml()

        record_time = t + solve_time_step if transient else t
        if transient:
            self.time = record_time
        for probe in self.probes:
            probe.record(self.fields, record_time)

    def conservation_records(self):
        """ConservationSolver: heat_balance of the last solve over the free (not held) cells, from the assembled
        system (DiffusionSystem.balance_terms): heat input = net boundary outflow + losses + stored heat rate."""
        system = self.system
        reason = system.balance_skip_reason()
        if reason is not None:
            return [{'check': 'heat_balance', 'skipped': reason}]
        terms = system.balance_terms()
        gross, noise = terms['gross'], terms['noise']
        if gross <= noise:   # |imbalance| <= gross: nothing above the solve's own precision to judge
            return [{'check': 'heat_balance', 'skipped': 'no heat flow above the solve precision in the last solve'}]
        return [{'check': 'heat_balance', 'residual': max(0.0, abs(terms['imbalance']) - noise) / gross,
                 'label': 'transient step' if system.capacity_over_dt is not None else 'steady solve',
                 'terms': {'heat_input': terms['source'], 'boundary_inflow': terms['boundary_inflow'],
                           'losses': terms['losses'], 'azimuthal_sink': terms['azimuthal'],
                           'stored_rate': terms['stored'], 'imbalance': terms['imbalance'], 'gross_flow': gross,
                           'noise_allowance': noise},
                 'note': 'W (2D planar: per metre of depth; axisymmetric: whole ring); boundary_inflow includes held '
                         'cells and outer faces; residual = (|imbalance| - noise_allowance) / gross_flow'}]

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next run re-solves from the last field."""
        for probe in self.probes:
            probe.clear()

    def dt_limit(self) -> float:
        return self.time_step if self.time_mode == 'transient' else math.inf

    def state(self) -> dict:
        fields = self.fields
        return heat_state(fields.T, self._T0_device, fields.Q, fields.Q_ext, self.domain.materials)

    def inject_source(self, name: str, array) -> None:
        if name != 'volumetric_power':
            raise ValueError(
                f"HeatPhysics accepts source 'volumetric_power'; got '{name}'")
        self.xp.copyto(self.fields.Q, self.xp.asarray(array, dtype=DTYPE))

    def renderer(self):
        return HeatRenderer(self)

    # --- optimization study (core.fv_adjoint.DiffusionDesignMixin hooks) ---

    def _design_arrays(self):
        return ('k_xx', 'k_yy')

    @property
    def _design_value_offset(self):
        return self.T0   # mean objectives report T, the system solves T - T0

    def _design_refusal(self):
        if self._radiation:
            return 'radiation makes the steady solve nonlinear, which the adjoint does not cover'
        if self.time_mode == 'transient':
            return 'the adjoint covers the steady solve only (time_mode stationary)'
        return None

    # --- heat-specific API (shared settings, set_face_bc, add_boundary_flux, probes: DiffusionPhysicsBase) ---

    def add_fixed_temperature(self, mask, T, inside=None) -> None:
        """Pin T [K] (scalar or full-grid array) on window cells under mask; also writes T. inside(x, y) -> bool (host,
        the drawn held region; 2D) puts the held edge at its drawn position (core.cut_cells cut cells)."""
        system = self.system
        mask_window = system.window_mask(mask, 'fixed temperature')
        temperature = system.window_values(T, 'fixed temperature', system.dtype)
        system.set_fixed(mask_window, temperature - self.T0)
        if inside is not None:
            locate_held_edges(system, mask_window, inside)
        self.xp.copyto(self._T_window, temperature, where=mask_window)
        self._temperature_changed()

    def set_conformal_boundaries(self, locator):
        """solver_defaults.conformal_boundaries: held features pass locator.inside(entities) (model.boundary_locator,
        duck-typed) to add_fixed_temperature, perimeter heat_flux / convection take the drawn outline, k = 0 walls
        become cut cells at the first assembly (re-located when the conducting cells change); None = staircased."""
        self.conformal_locator = locator
        self._set_insulated_wall_locator(locator)

    def add_surface_loss(self, mask, conductance, T_ext) -> None:
        """Add a perimeter loss of total conductance [W/(m K)] per cell (full-grid array; axisymmetric: whole ring W/K)
        * (T - T_ext) on window cells under mask (cut-cell convection; volume fractions never rescale it)."""
        system = self.system
        mask_window = system.window_mask(mask, 'surface loss')
        dtype = system.dtype
        conductance_window = system.window_values(conductance, 'surface loss conductance', dtype)
        T_ext_window = system.window_values(T_ext, 'surface loss T_ext', dtype)
        system.add_surface_loss(mask_window, conductance_window, T_ext_window, self.T0)

    def add_volumetric_loss(self, mask, h_volumetric, T_ext) -> None:
        """Add a loss h_volumetric [W/(m^3 K)] * (T - T_ext) on window cells under mask (scalars or full-grid arrays)."""
        if np.isscalar(h_volumetric) and h_volumetric < 0.0:
            raise ValueError(f"h_volumetric must be >= 0, got {h_volumetric}")
        system = self.system
        mask_window = system.window_mask(mask, 'volumetric loss')
        dtype = system.dtype
        h_window = system.window_values(h_volumetric, 'volumetric loss h', dtype)
        T_ext_window = system.window_values(T_ext, 'volumetric loss T_ext', dtype)
        system.add_diagonal_loss(mask_window, h_window, T_ext_window, self.T0)

    def add_perimeter_loss(self, weights, h, T_ext) -> None:
        """Convective loss h [W/(m^2 K)] * perimeter area * (T - T_ext) on the window cells with weights > 0 (as
        add_radiation: 3D object surfaces pass the BoxValues of BuildContext.perimeter_weights); h, T_ext scalars."""
        if not (math.isfinite(h) and h >= 0.0 and math.isfinite(T_ext)):
            raise ValueError(f"heat '{self.name}': perimeter convection needs a finite h >= 0 and T_ext, got {h}, "
                             f'{T_ext}')
        cells, area = self._weighted_cells(weights)
        if not int(cells.size) or h == 0.0:
            return
        dtype = self.system.dtype
        conductance = (float(h) * area).astype(dtype)
        self.system.add_cell_loss(cells, conductance, (conductance * (float(T_ext) - self.T0)).astype(dtype))

    def add_radiation(self, weights, emissivity, ambient_temperature) -> None:
        """Surface-to-ambient radiation eps sigma (T^4 - T_amb^4) per radiating area of the window cells with weights
        > 0 (full-grid radiating area / cell volume [1/m], as definition_helpers.perimeter_flux_weights; 3D a
        BoxValues on its box)."""
        cells, area = self._weighted_cells(weights)
        self._add_radiating_cells(cells, area, emissivity, ambient_temperature)

    def _weighted_cells(self, weights) -> tuple:
        """(flat unique window cells with weights > 0, weight x geometric cell area / volume there [m^2 per m; m^2 in
        3D]) of perimeter weights [1/m]: a full-grid array, or a BoxValues read on its box only (no window-sized
        temporary)."""
        system = self.system
        xp = self.xp
        if isinstance(weights, BoxValues):
            target, source = weights.window_part(system.window)
            local = xp.nonzero(source > 0)
            shape = system.window_shape
            index = [axis_local + part.start for axis_local, part in zip(local, target)]
            cells = (index[0] * shape[1] + index[1]) * shape[2] + index[2]
            area = source[local].astype(system.dtype) * system.geometric_cell_area[target][local]
            return cells, area
        weight = xp.asarray(weights, dtype=system.dtype)[system.window].ravel()
        cells = xp.flatnonzero(weight > 0)
        return cells, weight[cells] * system.geometric_cell_area.ravel()[cells]

    def add_face_radiation(self, face, emissivity, ambient_temperature) -> None:
        """Surface-to-ambient radiation on an outer face (its area on the boundary cells; axis faces have none)."""
        system = self.system
        axis = 'xyz'.index(face[0])
        last = face.endswith('hi')
        shape = system.window_shape
        if system.dimensions == 3:
            separable = system.metric_3d.face_area[axis]
            factors = [separable.along_x, separable.along_y, separable.along_z]
        else:
            separable = (system.metric.x_face_area, system.metric.y_face_area)[axis]
            factors = [separable.along_x, separable.along_y]
        factors[axis] = factors[axis][[-1 if last else 0]]   # the face itself (n + 1 entries along the axis)
        area = factors[0]
        for factor in factors[1:]:
            area = np.multiply.outer(area, factor)
        index = [np.arange(count) for count in shape]
        index[axis] = np.array([shape[axis] - 1 if last else 0])
        cells = np.ravel_multi_index(np.ix_(*index), shape).ravel()
        area = area.ravel()
        keep = area > 0.0
        self._add_radiating_cells(self.xp.asarray(cells[keep]), self.xp.asarray(area[keep], dtype=system.dtype),
                                  emissivity, ambient_temperature)

    def _add_radiating_cells(self, cells, area, emissivity, ambient_temperature):
        """Register one radiation term (flat window cells, radiating area [m^2 per m; m^2 in 3D; whole ring W/K
        weights axisymmetric]) and linearise it at the current T."""
        check_radiation(self.name, emissivity, ambient_temperature)
        if not int(cells.size) or emissivity == 0.0:
            return
        zeros = self.xp.zeros(cells.shape, dtype=self.system.dtype)
        self._radiation.append([cells, area, float(emissivity) * STEFAN_BOLTZMANN, float(ambient_temperature),
                                zeros, zeros.copy(), None])
        self._linearise_radiation()

    def _linearise_radiation(self, keep_settled: bool = False) -> tuple:
        """Linearisation of every radiation term at the current T (loss A c (T^4 - T_amb^4) ~ A (q_k + g (T - T_k)),
        radiation_linearisation) written as a cell loss on the rise; returns (largest change of a radiating cell's T
        since its previous linearisation over max(largest T, T_amb), inf at the first; coldest radiating T [K]).
        keep_settled: nothing written when the change is within RADIATION_TOLERANCE."""
        xp = self.xp
        system = self.system
        rise = self._current_rise().reshape(-1)
        temperatures, change, coldest = [], 0.0, math.inf
        for cells, _, _, ambient, _, _, linearised_at in self._radiation:
            temperature = rise[cells].astype(np.float64) + self.T0
            temperatures.append(temperature)
            # one host sync per term (accepted: a nonlinear loop, core sub file)
            moved = xp.max(xp.abs(temperature - linearised_at)) if linearised_at is not None else xp.zeros(())
            low, high, moved = (float(value) for value in to_host(xp.stack(
                (xp.min(temperature), xp.max(temperature), moved))))
            coldest = min(coldest, low)
            change = math.inf if linearised_at is None else max(change, moved / max(high, ambient))
        if keep_settled and change <= RADIATION_TOLERANCE:
            return change, coldest
        for term, temperature in zip(self._radiation, temperatures):
            cells, area, coefficient, ambient, conductance_old, drive_old, _ = term
            slope, loss = radiation_linearisation(temperature, coefficient, ambient)
            conductance = (area * slope).astype(system.dtype)
            drive = (area * (slope * (temperature - self.T0) - loss)).astype(system.dtype)
            system.add_cell_loss(cells, conductance - conductance_old, drive - drive_old)
            term[4], term[5], term[6] = conductance, drive, temperature
        return change, coldest

    def add_heat_source(self, mask, Q) -> None:
        """Add Q [W/m^3] (scalar or full-grid array) to Q_ext on window cells under mask; 3D: also an (nx, ny, 1)
        layer broadcast along z (eval_field of x, y) or a BoxValues (added on its box: DiffusionSystem.add_masked)."""
        system = self.system
        system.add_masked(self._applied_source_window, system.window_mask(mask, 'heat source'), Q, 'heat source Q')

    def add_point_heat_source(self, ix: int, iy: int, line_power: float, iz: int = None) -> None:
        """Add a line source P [W/m] in full-grid cell (ix, iy): Q_ext += P / cell area; axisymmetric: P [W] is the
        ring's total power, Q_ext += P / ring volume (on the axis cell a point source; at an order m != 0 the order-m
        part of a point source P at phi = 0); 3D (iz given): P [W] is a point source, Q_ext += P / (dx_i dy_j dz_k)."""
        system = self.system
        system.require_window_cell(ix, iy, 'point heat source', iz)
        cell = (ix, iy) if iz is None else (ix, iy, iz)
        self.fields.Q_ext[cell] += DTYPE(float(line_power) / system.cell_volume(*cell))

    def add_point_heat_source_at(self, x: float, y: float, line_power: float, z: float = None) -> None:
        """add_point_heat_source in the cell containing physical (x, y) [m] (3D: (x, y, z), P in W)."""
        position = self._physical_position(x, y, z)
        self.domain.validate_physical_pos(*position, 'Point heat source')
        ix, iy, *iz = self.domain.pos_to_cell(*position)
        self.add_point_heat_source(ix, iy, line_power, *iz)

    def set_initial_temperature(self, mask, T) -> None:
        """Write T [K] (scalar or full-grid array; 3D also a layer or a BoxValues) on window cells under mask."""
        system = self.system
        system.copy_masked(self._T_window, system.window_mask(mask, 'initial temperature'), T, 'initial temperature')
        self._temperature_changed()

    def rebuild_operator(self) -> None:
        """Re-assemble operator, fixed-cell elimination, anchor check and the linear solver's factor / preconditioner."""
        if self._assembled_time_step is None:
            time_step = self.time_step if self.time_mode == 'transient' else math.inf
        else:
            time_step = self._assembled_time_step
        self._assemble(time_step)

    def temperature_rise(self):
        """T - T0 [K] over the window as float32, from the solve-precision rise."""
        return self._current_rise().astype(DTYPE)

    def warm_start_fields(self) -> dict:
        """Host copies of the window rise T - T0 and coupled Q, to seed a build on the same mesh (sweep warm start)."""
        return {'rise': np.array(to_host(self._current_rise())), 'Q': np.array(to_host(self._Q_window))}

    def seed_warm_start(self, fields) -> tuple:
        """Write warm_start_fields() of another build (rise on free cells, Q); returns the state slots now seeded."""
        self._current_rise()   # resync a stale rise first: the seed must not be overwritten by the next assembly
        self.system.seed_unknown(fields['rise'])
        _rise_to_temperature(self.system.unknown2d, self.T0, self._T_window)
        self._extend_into_pml()
        self.xp.copyto(self._Q_window, self.xp.asarray(fields['Q'], dtype=DTYPE))
        return ('T', 'Q')

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---
    def solution_state(self, materials=False) -> dict:
        """Host copies of what the renderer reads: full-grid T, Q, Q_ext, the system's solution_state (rise, face
        rhs: heat_flux_abs), the face BCs, time and step marks; materials: the k arrays (heat_flux_abs) too."""
        state = {'fields': host_copies(self._solution_arrays()), 'system': self.system.solution_state(),
                 'bcs': {face: getattr(self.bcs, face) for face in self.system.faces}, 'time': self.time,
                 'theta_stale': self._theta_stale, 'capacity_stale': self._capacity_stale,
                 'assembled_time_step': self._assembled_time_step}
        if materials:
            state['materials'] = host_copies(self._conduction_arrays())
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back in place; a state of an older assembly dirties the operator, so heat_flux_abs
        re-assembles from the restored k / BCs (and the live state after it: one re-assembly at the next step)."""
        write_host_copies(self._solution_arrays(), state['fields'])
        for face, bc in state['bcs'].items():   # BCSides are replaced, never mutated: references suffice
            setattr(self.bcs, face, bc)
        if 'materials' in state:
            write_host_copies(self._conduction_arrays(), state['materials'])
        self.system.restore_solution(state['system'])
        self.time = state['time']
        self._theta_stale = state['theta_stale']
        self._capacity_stale = state['capacity_stale']
        self._assembled_time_step = state['assembled_time_step']

    def _solution_arrays(self) -> dict:
        fields = self.fields
        return {'T': fields.T, 'Q': fields.Q, 'Q_ext': fields.Q_ext}

    def _conduction_arrays(self) -> dict:
        """MaterialGrid arrays of the conduction operator (k_zz on a 3D domain only)."""
        materials = self.domain.materials
        names = ('k_xx', 'k_yy', 'k_xy', 'k_zz') if self.system.dimensions == 3 else ('k_xx', 'k_yy', 'k_xy')
        return {name: getattr(materials, name) for name in names}

    def add_thermal_noise(self, monitor):
        """Register a thermal_noise.ThermalNoiseMonitor (thermal_noise study hook solve_thermal_noise fills it)."""
        if self.system.dimensions != 2 or not self.system.metric.cartesian_planar:
            raise ValueError(f"heat '{self.name}': thermal noise needs a planar 2D heat physics on a Cartesian grid")
        self.noise_monitors.append(monitor)
        return monitor

    def solve_thermal_noise(self, physics_by_name, frequencies, progress=None) -> None:
        """Thermal_noise study hook: spectra of every noise monitor at `frequencies` [Hz] (physics_by_name: the runner's
        physics, mode physics already solved); progress(done, total) per (frequency, axial sample) shift of each
        monitor; the line-block device state is released afterwards."""
        operators = {}
        shifted_solver = self.shifted_solver if self.shifted_solver is not None else SparseDirectSolver()

        def operator_for(particle=None):
            """The HarmonicHeatOperator, or with particle = (cells, diffusivity, number density) a
            HarmonicParticleOperator; one per distinct input (built on first use)."""
            if particle is None:
                key = 'heat'
                if key not in operators:
                    operators[key] = HarmonicHeatOperator(self, shifted_solver)
            else:
                cells, diffusivity, number_density = particle
                key = (cells.tobytes(), float(diffusivity), float(number_density))
                if key not in operators:
                    operators[key] = HarmonicParticleOperator(self, cells, diffusivity, number_density,
                                                              shifted_solver)
            return operators[key]

        try:
            for monitor in self.noise_monitors:
                solve_noise_monitor(self, monitor, physics_by_name, frequencies, operator_for, progress)
        finally:
            if isinstance(shifted_solver, LineBlockSolver):
                shifted_solver.release()   # device state only: the work record stays

    def heat_flux_magnitude(self):
        """Conductive heat-flux magnitude [W/m^2] at window cell centres, float32 (axis faces + the k_xy cross flux; 0
        in fixed-temperature cells; 3D: over x, y, z); re-assembles first when k, BCs or held cells changed."""
        self._refresh_post_processing()
        flux_components = self.system.flux_at_centres()
        return self.xp.sqrt(sum(component * component for component in flux_components)).astype(DTYPE)

    def error_indicator(self):
        """S7.7 hook: the Kelly heat-flux jump eta^2 parts (2, *window) of DiffusionPhysicsBase, after the re-assembly /
        rise resync of heat_flux_magnitude."""
        self._refresh_post_processing()
        return super().error_indicator()

    # --- internals ------------------------------------------------------------

    def _refresh_post_processing(self):
        """Re-assemble when k, BCs or held cells changed (also resyncs a stale rise), else resync a stale rise."""
        if self.system.operator_dirty:
            self.rebuild_operator()
        elif self._theta_stale:
            self._sync_rise_from_temperature()

    def _assemble(self, time_step):
        """Assemble the system with the window k arrays (+ rho cp area / dt for a finite time_step)."""
        if self._theta_stale:
            self._sync_rise_from_temperature()
        materials = self.domain.materials
        system = self.system
        window = system.window
        capacity_over_dt = self._capacity_over_dt(time_step) if math.isfinite(time_step) else None
        c_zz = materials.k_zz[window] if system.dimensions == 3 else None
        system.assemble(materials.k_xx[window], materials.k_yy[window], materials.k_xy[window],
                        self.bcs, self.T0, capacity_over_dt, c_zz=c_zz)
        self._assembled_time_step = time_step
        self._capacity_stale = False

    def _capacity_over_dt(self, time_step):
        """rho cp x cell area / time_step [W/K] on the window (solve dtype)."""
        materials = self.domain.materials
        system = self.system
        window = system.window
        dtype = system.dtype
        heat_capacity = materials.rho[window].astype(dtype) * materials.cp[window].astype(dtype) * system.cell_area
        return heat_capacity / time_step

    def _sync_rise_from_temperature(self):
        _temperature_to_rise(self._T_window, self.T0, self.system.unknown2d)
        self._theta_stale = False

    def _current_rise(self):
        if self._theta_stale:
            self._sync_rise_from_temperature()
        return self.system.unknown2d

    def _temperature_changed(self):
        # T was written directly: resync the rise, re-pin empty cells, refresh the PML ring.
        self._theta_stale = True
        self.system.operator_dirty = True
        self._extend_into_pml()
