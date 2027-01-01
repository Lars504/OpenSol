"""HeatPhysics: anisotropic heat conduction (planar, axisymmetric, polar / spherical or 3D), steady or implicit-Euler
transient, on core.fv_diffusion's DiffusionSystem."""
import math

import numpy as np

from ...core.backend import array_module_of, cp, to_host
from ...core.box_values import BoxValues
from ...core.constants import DTYPE, STEFAN_BOLTZMANN
from ...core.cut_cells import locate_held_edges
from ...core.fv_adjoint import DiffusionDesignMixin
from ...core.fv_diffusion import DiffusionPhysicsBase, host_copies, write_host_copies
from ...core.iteration_log import IterationStream, active_log
from ...core.kernels import twin
from ...core.monitors import probe_counts, rewind_probes
from ...solvers.line_block import LineBlockSolver
from ...solvers.sparse_direct import SparseDirectSolver

from .fields import TemperatureField2D, TemperatureField3D, heat_state
from .boundaries import HeatBoundaryConfig
from .contact_layers import (CONTACT_TOLERANCE, ContactDiffusionSystem, ContactLaw, constant_conductance,
                             contact_stream, contact_unconverged)
from ..em.index_reference import record_reference_index
from .materials import THERMAL_SCHEMA
from .renderer import HeatRenderer
from .thermal_noise import HarmonicHeatOperator, HarmonicParticleOperator, solve_noise_monitor


# MaterialGrid arrays the assembled conduction operator depends on (k_zz only on a 3D domain); rho / cp enter only the
# transient capacity term, replaced by DiffusionSystem.refresh_capacity (steady heat never reads them).
_OPERATOR_MATERIALS = frozenset({'k_xx', 'k_yy', 'k_zz', 'k_xy'})
CAPACITY_MATERIALS = frozenset({'rho', 'cp'})

# setting initial_state (as physics/mechanics/nonlinear_state)
INITIAL_VALUES, STATIC_EQUILIBRIUM = 'initial_values', 'static_equilibrium'
INITIAL_STATES = (INITIAL_VALUES, STATIC_EQUILIBRIUM)
# Anchor message parts of the singular-system check (FV DiffusionSystem and the FEM systems: solver_fem).
ANCHOR_TEXT = 'temperature / convection {boundary}, fixed-temperature {held} or volumetric loss'
REMEDY_TEXT = ('Anchor every conducting region, or solve in transient mode from given temperatures (initial_state '
               'initial_values) with rho and cp set there.')
# Surface-to-ambient radiation (Newton-linearised at the radiating cells' T): re-linearisations of a steady solve, and
# its convergence = the largest change of a radiating cell's T between two linearisations over the largest T
RADIATION_MAX_ITERATIONS = 50
RADIATION_TOLERANCE = 1e-7
# Phase change (latent heat, transient steps only): enthalpy Newton iterations per step, converged when the largest
# temperature change of a phase cell between two iterations is below PHASE_TOLERANCE x its transition interval dT
PHASE_MAX_ITERATIONS = 40
PHASE_TOLERANCE = 1e-6
PHASE_MIN_STEP_SCALE = 2.0 ** -12   # smallest backtracking fraction of a phase-change Newton step (then taken)
_ENTHALPY_INVERSION_ITERATIONS = 80   # safeguarded Newton per cell (bisection alone gains 2^-80 of L / cp)


# Rules HeatPhysics and solver_fem.FEMHeatMixin (triangles, tetrahedra) share.
class SteadyStart:
    """initial_state of transient heat: the T of the features ('initial_values'), or the steady solution of the loads
    and couplings at the start ('static_equilibrium'), which step(t, inf) solves: the one steady loop of step, with its
    radiation and contact rounds (MultiphysicsRunner.start; loops with other physics or k(T): study
    ._solve_steady_start)."""

    initial_state = INITIAL_VALUES
    _start_solved = False   # since the last reset_records

    def set_initial_state(self, initial_state) -> None:
        if initial_state not in INITIAL_STATES:
            raise ValueError(f"heat '{self.name}': initial_state must be one of {', '.join(INITIAL_STATES)}, got "
                             f'{initial_state!r}')
        self.initial_state = initial_state

    @property
    def starts_steady(self) -> bool:
        return self.time_mode == 'transient' and self.initial_state == STATIC_EQUILIBRIUM

    def solve_start(self, t) -> None:
        if self.starts_steady:
            self.step(t, math.inf)

    def _begin_step(self, t, transient) -> None:
        """First thing in step: a first time step that nobody made the start state for solves it; a steady solve of
        the start leaves one probe sample, however often the loop repeats it."""
        if not self.starts_steady:
            return
        if not transient:
            self._start_solved = True
            self._clear_probes()
        elif not self._start_solved:
            self.solve_start(t)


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


def radiation_stream(name) -> IterationStream:
    """core.iteration_log stream of the steady radiation re-linearisations of heat physics `name`."""
    return IterationStream(f'{name}/radiation', name, 'settling the radiated heat (it grows as T^4)',
                           'Newton re-linearisation of the radiation, one heat solve each',
                           'largest temperature change of a radiating cell / largest temperature',
                           tolerance=RADIATION_TOLERANCE, solve_label='steady solve')


def radiation_unconverged(name, iterations, radiating) -> str:
    """The runtime warning of a steady radiation loop that did not settle in `iterations` solves."""
    return (f"heat '{name}': the radiation re-linearisation did not converge in {iterations} solves (largest "
            f'relative temperature change on radiating {radiating} above {RADIATION_TOLERANCE:g}); the last solve is '
            'kept')

def check_phase_change(name, T_pc, dT, L) -> None:
    """ValueError unless T_pc > 0 K, dT > 0 K and L >= 0 J/kg (all finite)."""
    if not (math.isfinite(T_pc) and T_pc > 0.0 and math.isfinite(dT) and dT > 0.0 and math.isfinite(L)
            and L >= 0.0):
        raise ValueError(f"heat '{name}': phase change needs T_pc > 0 K, dT > 0 K and L >= 0 J/kg, got "
                         f'{T_pc}, {dT}, {L}')


def phase_unconverged(name, time, change) -> str:
    """The runtime warning of an enthalpy Newton loop that did not settle in PHASE_MAX_ITERATIONS solves."""
    return (f"heat '{name}': the phase-change iteration did not converge in {PHASE_MAX_ITERATIONS} solves at "
            f't = {time:.6g} s (largest change {change:.3g} dT above {PHASE_TOLERANCE:g}); the last iterate is '
            'kept: shorten time_step or widen dT')


def phase_fraction(temperature, centre, width, xp) -> tuple:
    """(liquid fraction alpha, d alpha / dT [1/K]) of the smoothed phase change: alpha = 3 s^2 - 2 s^3 with
    s = clip((T - T_pc) / dT + 1/2, 0, 1) (0 below T_pc - dT / 2, 1 above T_pc + dT / 2, C1 at both ends)."""
    s = xp.clip((temperature - centre) / width + 0.5, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s), 6.0 * s * (1.0 - s) / width


def invert_phase_enthalpy(target, start_temperature, start_fraction, cp, latent, centre, width, guess, xp):
    """Per cell the T with cp (T - T_n) + L (alpha(T) - alpha_n) = target [J/kg] (T_n = start_temperature): Newton
    safeguarded by the bracket the bounds 0 <= alpha <= 1 give (the function is increasing: slope >= cp > 0)."""
    low = start_temperature + (target - latent * (1.0 - start_fraction)) / cp
    high = start_temperature + (target + latent * start_fraction) / cp
    temperature = xp.clip(guess, low, high)
    for _ in range(_ENTHALPY_INVERSION_ITERATIONS):
        fraction, slope = phase_fraction(temperature, centre, width, xp)
        residual = cp * (temperature - start_temperature) + latent * (fraction - start_fraction) - target
        low = xp.where(residual <= 0.0, temperature, low)
        high = xp.where(residual >= 0.0, temperature, high)
        newton = temperature - residual / (cp + latent * slope)
        updated = xp.where((newton >= low) & (newton <= high), newton, 0.5 * (low + high))
        moved = float(xp.max(xp.abs(updated - temperature) / width))   # one host sync per Newton step
        temperature = updated
        if moved <= 1e-13:
            break
    return temperature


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


class HeatPhysics(SteadyStart, DiffusionDesignMixin, DiffusionPhysicsBase):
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

        system = ContactDiffusionSystem(   # DiffusionSystem itself without a contact layer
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
        self.contact_iterations = 0     # steady R(T) rounds of the contact layers solved (work counter)
        self.runtime_warnings = []      # append-only study log (an unconverged radiation / contact / phase-change loop)
        # phase change (add_phase_change; transient steps only): {'cells' flat window, 'grid_cells' flat full grid,
        # 'centre' T_pc, 'width' dT, 'latent' L} per-cell device arrays (float64), the window bool 'mask'; None = none
        self._phase = None
        self._phase_capacity = None   # (cells, rho V L d alpha / dT [J/K]) of the last phase iteration (C / dt part)
        self._phase_drive = None      # (cells, -rho V dH / dt [W]) the last phase iteration left in extra_rhs
        self.phase_iterations = 0     # enthalpy Newton solves beyond the first of each step (work counter)
        # surface-to-surface radiation (add_surface_to_surface): per feature (host window bool union, eps, T_amb), the
        # shared (side, enclosure, shadowing); the built surface_radiation.SurfaceRadiation and its owner-cell map
        self._s2s_sets = []
        self._s2s_settings = None
        self._s2s = None
        self.s2s_patches = 0          # radiating patches of the enclosure (work counter)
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
        the current (unheated) permittivity, build and linearise a surface-to-surface enclosure (its losses may anchor)
        and assemble (fails early on singular setups)."""
        record_reference_index(self.domain.materials)
        if self._s2s_sets and self._s2s is None:
            self._linearise_radiation()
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
        if self.start_is_solved(t, dt):
            return
        transient = (self.time_mode == 'transient' and dt is not None and math.isfinite(dt))
        solve_time_step = float(dt) if transient else math.inf
        if not solve_time_step > 0.0:
            raise ValueError(f"heat '{self.name}': transient step needs dt > 0, got {dt}")
        self._begin_step(t, transient)

        system = self.system
        # contact layers with R(T): the mean interface temperature of the step start (transient, lagged as k(T)); a
        # steady solve iterates it together with the radiation below
        contacts_follow = system.contacts_follow_temperature
        if contacts_follow and transient:
            self._current_rise()   # resync a stale rise: the layers read it
            system.update_contacts(self.T0)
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
        radiating = bool(self._radiation or self._s2s_sets)
        contact_loop = contacts_follow and not transient
        iterations = RADIATION_MAX_ITERATIONS if ((radiating or contact_loop) and not transient) else 1
        log = active_log() if iterations > 1 else None
        change = contact_change = 0.0
        for iteration in range(iterations):
            if contact_loop:
                self._current_rise()
                contact_change = system.update_contacts(self.T0, keep_settled=iteration > 0, accelerate=True)
                if log is not None and iteration:
                    log.add(contact_stream(self.name), iteration, contact_change)
            if radiating:
                change, coldest = self._linearise_radiation(keep_settled=iteration > 0, accelerate=not transient)
                if log is not None and iteration:
                    log.add(radiation_stream(self.name), iteration, change)
            if radiating or contact_loop:
                settled = (iteration > 0 and change <= RADIATION_TOLERANCE and contact_change <= CONTACT_TOLERANCE)
                if radiating and (transient or settled):   # the T of the last step / the settled solve
                    check_radiating_temperature(self.name, coldest, 'cells')
                if settled:
                    break
                if iteration:
                    self.radiation_iterations += int(radiating)
                    self.contact_iterations += int(contact_loop)
            if (radiating and system.operator_dirty and solve_time_step == self._assembled_time_step
                    and not (transient and self._capacity_stale)):
                system.refresh_diagonal()   # only the losses changed: no re-assembly when it succeeds
            if (system.operator_dirty or solve_time_step != self._assembled_time_step
                    or (transient and self._capacity_stale)):
                self._assemble(solve_time_step)   # also resyncs a stale rise from T
            if transient and self._phase is not None:
                self._solve_phase_change(solve_time_step)
            else:
                system.build_rhs(self._Q_window, self._applied_source_window)
                system.solve()
        else:
            if iterations > 1 and radiating and not change <= RADIATION_TOLERANCE:
                self.runtime_warnings.append(radiation_unconverged(self.name, iterations, 'cells'))
            if iterations > 1 and contact_loop and not contact_change <= CONTACT_TOLERANCE:
                self.runtime_warnings.append(contact_unconverged(self.name, iterations, system.interface_temperatures))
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
        self._clear_probes()
        self._start_solved = False

    def _clear_probes(self) -> None:
        for probe in self.probes:
            probe.clear()

    variable_time_step = True

    def dt_limit(self) -> float:
        return self.time_step if self.time_mode == 'transient' else math.inf

    # --- steps taken back (PhysicsSolver.repeat_refusal) ---
    def repeat_refusal(self) -> str:
        return ''

    def step_state(self):
        """(rise, T, time, probe sample counts): radiation, contact layers and phase change restart from the rise."""
        return self._current_rise().copy(), self.fields.T.copy(), self.time, probe_counts(self.probes)

    def restore_step(self, state) -> None:
        rise, temperature, self.time, samples = state
        self.xp.copyto(self.system.unknown2d, rise)
        self.xp.copyto(self.fields.T, temperature)
        self._theta_stale = False
        rewind_probes(self.probes, samples)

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
        if self._radiation or self._s2s_sets:
            return 'radiation makes the steady solve nonlinear, which the adjoint does not cover'
        if self.time_mode == 'transient':
            return 'the adjoint covers the steady solve only (time_mode stationary)'
        if self.system.has_contact_layers:
            return 'the adjoint derivative of a face with a contact layer is not implemented'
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

    def _linearise_radiation(self, keep_settled: bool = False, accelerate: bool = False) -> tuple:
        """Linearisation of every radiation term at the current T (loss A c (T^4 - T_amb^4) ~ A (q_k + g (T - T_k)),
        radiation_linearisation) written as a cell loss on the rise, and of the surface-to-surface enclosure
        (_linearise_s2s; accelerate: Anderson on its patch temperatures, a steady loop); returns (largest change of a
        radiating cell's / patch's T since its previous linearisation over max(largest T, T_amb), inf at the first;
        coldest radiating T [K]). keep_settled: nothing written when the change is within RADIATION_TOLERANCE."""
        xp = self.xp
        system = self.system
        rise = self._current_rise().reshape(-1)
        temperatures, change, coldest = [], 0.0, math.inf
        patch_temperature = None
        if self._s2s_sets:
            if self._s2s is None:
                self._build_s2s()
            term = self._s2s['term']
            patch_temperature = (np.asarray(to_host(rise[self._s2s['cells']]), dtype=np.float64)[self._s2s['inverse']]
                                 + self.T0)
            coldest = float(np.min(patch_temperature))
            change = term.change(patch_temperature)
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
        if patch_temperature is not None:
            self._linearise_s2s(patch_temperature, accelerate, restart=not keep_settled)
        return change, coldest

    def add_surface_to_surface(self, mask, emissivity, ambient_temperature, side='outside', enclosure='open',
                               shadowing=True) -> None:
        """Register the object union `mask` (full-grid bool) as radiating surfaces of the surface-to-surface enclosure
        (one per physics: every feature shares side / enclosure / shadowing): diffuse grey eps, T_amb seen through the
        ambient view factor; built and first linearised by finalize (surface_radiation.tensor_patches: the faces
        between the owner and medium cells). Cartesian planar 2D and Cartesian 3D only."""
        check_radiation(self.name, emissivity, ambient_temperature)
        system = self.system
        if system.dimensions == 2 and not system.metric.cartesian_planar:
            raise ValueError(f"heat '{self.name}': surface-to-surface radiation needs a planar Cartesian 2D or a "
                             'Cartesian 3D model (no axisymmetric or polar view factors)')
        if system.dimensions == 3 and system.metric_3d.coordinates.polar:
            raise ValueError(f"heat '{self.name}': surface-to-surface radiation needs Cartesian 3D coordinates, not a "
                             'cylindrical sector')
        if side not in ('outside', 'inside') or enclosure not in ('open', 'closed'):
            raise ValueError(f"heat '{self.name}': side must be 'outside' / 'inside' and enclosure 'open' / 'closed', "
                             f'got {side!r}, {enclosure!r}')
        settings = (side, enclosure, bool(shadowing))
        if self._s2s_settings is not None and settings != self._s2s_settings:
            raise ValueError(f"heat '{self.name}': every surface_to_surface_radiation feature of one physics forms one "
                             f'enclosure and needs the same side, enclosure and shadowing ({self._s2s_settings} vs '
                             f'{settings})')
        self._s2s_settings = settings
        union = np.asarray(to_host(self.xp.asarray(mask)[system.window]), dtype=bool)
        self._s2s_sets.append((union, float(emissivity), float(ambient_temperature)))
        if self._s2s is not None:   # rebuilt (with every feature) at the next linearisation: drop its losses
            old = self._s2s
            system.add_cell_loss(old['cells'], -old['conductance'], -old['drive'])
            self._s2s = None

    def _build_s2s(self) -> None:
        """Patches, view factors and radiosity of the registered surfaces (host, once per build), the owner-cell map
        and zero applied losses; ValueError when an owner cell does not conduct."""
        from .surface_radiation import Enclosure, SurfaceRadiation, tensor_patches
        system = self.system
        side, enclosure, shadowing = self._s2s_settings
        edges = [np.asarray(axis_edges, dtype=np.float64)[window.start:window.stop + 1]
                 for axis_edges, window in zip(self.domain.cell_edges(), system.window)]
        unions, emissivity, ambient = zip(*self._s2s_sets)
        patches, owners = tensor_patches(list(unions), side, edges, emissivity, ambient)
        conductivity = np.asarray(to_host(self.domain.materials.k_xx[system.window]), dtype=np.float64).reshape(-1)
        if not np.all(conductivity[owners] > 0.0):
            raise ValueError(f"heat '{self.name}': {int(np.sum(conductivity[owners] <= 0.0))} radiating faces of "
                             'surface_to_surface_radiation lie on non-conducting cells (k = 0) on their solid side: '
                             "set k > 0 there or check the feature's side")
        label = f"heat '{self.name}' surface_to_surface_radiation"
        radiation = SurfaceRadiation(Enclosure(patches, enclosure == 'closed', shadowing, label), owners)
        cells, inverse = np.unique(owners, return_inverse=True)
        zeros = self.xp.zeros(cells.size, dtype=system.dtype)
        self._s2s = {'term': radiation, 'cells': self.xp.asarray(cells), 'inverse': inverse, 'count': cells.size,
                     'conductance': zeros, 'drive': zeros.copy()}
        self.s2s_patches = patches.count

    def _linearise_s2s(self, temperature, accelerate, restart) -> None:
        """Write the enclosure's linearisation at the patch T (or its Anderson point) as owner-cell losses:
        conductance A slope, drive A (slope (T_k - T0) - q_k) summed per owner cell."""
        s2s = self._s2s
        system = self.system
        point, slope, loss = s2s['term'].linearise(temperature, accelerate, restart)
        areas = s2s['term'].areas
        conductance = np.bincount(s2s['inverse'], areas * slope, minlength=s2s['count'])
        drive = np.bincount(s2s['inverse'], areas * (slope * (point - self.T0) - loss), minlength=s2s['count'])
        conductance = self.xp.asarray(conductance, dtype=system.dtype)
        drive = self.xp.asarray(drive, dtype=system.dtype)
        system.add_cell_loss(s2s['cells'], conductance - s2s['conductance'], drive - s2s['drive'])
        s2s['conductance'], s2s['drive'] = conductance, drive

    def add_contact_layer(self, masks, h) -> int:
        """Contact layer of conductance h [W/(m^2 K)] (k_film / d or 1 / R_c: a number > 0, or a contact_layers.
        ContactLaw h(T) at the interface temperatures) on the cell faces of the outlines of `masks` (full-grid
        bool arrays, one per object): heat (T_l - T_u) A / (r_l + 1 / h + r_u) per face, counted > 0 out of the first
        mask holding exactly one of its two cells. Returns the handle of the methods below. ValueError for no face, a
        face another layer has, and (at assembly) no face between two conducting cells."""
        members = [self.system.window_mask(mask, 'contact layer') for mask in masks]
        return self.system.add_contact_layer(members, self._contact_conductance(h))

    def set_contact_coefficient(self, handle, h) -> None:
        """New conductance h (as add_contact_layer) of a layer: re-assembled at the next step (a reused sweep
        build)."""
        self.system.set_contact_conductance(handle, self._contact_conductance(h))

    def contact_layer_totals(self, handle) -> tuple:
        """(heat flow out of the 'in' side [W; planar 2D: W/m; axisymmetric: the whole ring], area-weighted mean jump
        T_in - T_out [K]) of the last solve. Mirror images are the caller's (contact_layer_reached_faces)."""
        return self.system.contact_layer_totals(handle)

    def contact_layer_reached_faces(self, handle) -> set:
        """The outer faces ('x_lo', ...) the rim of a layer touches."""
        return self.system.contact_layer_reached_faces(handle)

    def _contact_conductance(self, h):
        if not isinstance(h, ContactLaw):
            return constant_conductance(self.name, h)
        if self.system.azimuthal_order:
            raise ValueError(f"heat '{self.name}': a temperature-dependent contact resistance needs azimuthal_order 0 "
                             '(at an order m != 0 the unknown is the amplitude of cos(m phi), not a temperature)')
        return h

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

    def add_phase_change(self, mask, T_pc, dT, L) -> None:
        """Latent heat L [J/kg] released / absorbed over T_pc -/+ dT / 2 [K] (smoothstep liquid fraction,
        phase_fraction) on the window cells under mask; transient steps solve the enthalpy form (_solve_phase_change),
        a steady solve ignores it. ValueError on cells another phase change already covers."""
        check_phase_change(self.name, T_pc, dT, L)
        xp = self.xp
        system = self.system
        mask_window = xp.asarray(system.window_mask(mask, 'phase change'), dtype=bool)
        if self._phase is not None and bool(xp.any(mask_window & self._phase['mask'])):
            raise ValueError(f"heat '{self.name}': two phase_change features cover the same cells; one material "
                             'has one transition per cell: make their selections disjoint')
        cells = xp.flatnonzero(mask_window.ravel())
        local = xp.unravel_index(cells, system.window_shape)
        grid_cells = xp.ravel_multi_index(tuple(index + window.start for index, window in zip(local, system.window)),
                                          system.grid_shape)
        count = cells.shape
        added = {'cells': cells, 'grid_cells': grid_cells, 'centre': xp.full(count, float(T_pc)),
                 'width': xp.full(count, float(dT)), 'latent': xp.full(count, float(L))}
        if self._phase is None:
            self._phase = dict(added, mask=mask_window)
        else:
            for key, values in added.items():
                self._phase[key] = xp.concatenate((self._phase[key], values))
            self._phase['mask'] = self._phase['mask'] | mask_window

    def phase_indicator(self):
        """Liquid fraction alpha(T) in [0, 1] of the phase_change cells (0 elsewhere), window float32."""
        xp = self.xp
        indicator = xp.zeros(self.system.window_shape, dtype=DTYPE)
        phase = self._phase
        if phase is not None and int(phase['cells'].size):
            temperature = self.fields.T.reshape(-1)[phase['grid_cells']].astype(np.float64)
            fraction, _ = phase_fraction(temperature, phase['centre'], phase['width'], xp)
            indicator.reshape(-1)[phase['cells']] = fraction.astype(DTYPE)
        return indicator

    def _linear_residual(self, values):
        """A_solve values - rhs (flat, solve dtype) of the eliminated system the linear solver solves (values: the
        unknown minus the held values)."""
        system = self.system
        return system.A_solve @ values - system.rhs

    def _solve_phase_change(self, time_step) -> None:
        """One implicit-Euler step with latent heat (enthalpy H = cp T + L alpha(T) per kg): Newton on H with the
        temperature recovered per cell. Iteration k solves rho V (H(T_k) + H'(T_k) (T - T_k) - H(T_n)) / dt +
        conduction = sources (the capacity rho V H'(T_k) / dt, the free phase cells' previous unknown set to T_k, the
        drive -rho V (H(T_k) - H(T_n)) / dt in extra_rhs), then steps along the Newton direction (H of the phase cells,
        T of the others) with backtracking on |F| (F = the linear residual + rho V (H(T) - H_lin(T)) / dt), each phase
        cell at the T whose H equals the stepped enthalpy (invert_phase_enthalpy): the full step alone cycles when a
        cell crosses the interval within a step that diffuses over several cells. Stops when a full step moves no
        phase cell by more than PHASE_TOLERANCE dT (else a run warning, the last iterate kept)."""
        xp = self.xp
        system = self.system
        dtype = system.dtype
        phase = self._phase
        if self._phase_drive is not None:   # the last step's drive leaves the system before this step's first solve
            old_cells, old_drive = self._phase_drive
            system.add_cell_loss(old_cells, xp.zeros(old_cells.shape, dtype=dtype), -old_drive)
            self._phase_drive = None
        free = system.free.reshape(-1)[phase['cells']] > 0   # held phase cells keep their held value
        cells = phase['cells'][free]
        if not int(cells.size):
            self._phase_capacity = None
            if system.operator_dirty and not system.refresh_capacity(self._capacity_over_dt(time_step)):
                self._assemble(time_step)
            system.build_rhs(self._Q_window, self._applied_source_window)
            system.solve()
            return
        grid_cells = phase['grid_cells'][free]
        centre, width, latent = (phase[key][free] for key in ('centre', 'width', 'latent'))
        materials = self.domain.materials
        density = materials.rho.reshape(-1)[grid_cells].astype(np.float64)
        heat_capacity = materials.cp.reshape(-1)[grid_cells].astype(np.float64)
        if not bool(xp.all((density > 0.0) & (heat_capacity > 0.0))):
            raise ValueError(f"heat '{self.name}': phase change needs rho > 0 and cp > 0 in every free phase-change "
                             'cell of a transient step: set them on the selected materials')
        mass = density * system.cell_area.reshape(-1)[cells].astype(np.float64)   # kg (planar 2D: per m of depth)
        storage = mass / time_step   # kg/s: rho V / dt
        unknown = system.unknown
        start_unknown = unknown.copy()   # theta^n of every cell: the previous unknown of the non-phase rows
        iterate = unknown.copy()         # the Newton iterate of every cell (phase cells: T_k - T0)
        start_temperature = start_unknown[cells].astype(np.float64) + self.T0
        start_fraction, _ = phase_fraction(start_temperature, centre, width, xp)
        temperature = start_temperature
        zeros = xp.zeros(cells.shape, dtype=dtype)
        drive_old = zeros
        for iteration in range(PHASE_MAX_ITERATIONS):
            fraction, slope = phase_fraction(temperature, centre, width, xp)
            enthalpy = heat_capacity * (temperature - start_temperature) + latent * (fraction - start_fraction)
            enthalpy_slope = heat_capacity + latent * slope
            self._phase_capacity = (cells, mass * latent * slope)
            drive = (-storage * enthalpy).astype(dtype)
            system.add_cell_loss(cells, zeros, drive - drive_old)
            drive_old = drive
            self._phase_drive = (cells, drive)
            if not system.refresh_capacity(self._capacity_over_dt(time_step)):
                self._assemble(time_step)
            xp.copyto(unknown, start_unknown)
            unknown[cells] = (temperature - self.T0).astype(dtype)
            system.build_rhs(self._Q_window, self._applied_source_window)
            xp.copyto(unknown, iterate)   # the solve starts from the iterate
            system.solve()
            fixed_values = system.fixed_values.reshape(-1)
            # |F(T_k)| = the linear residual at the iterate (H_lin = H there; after the solve: heat_fluid's linear solver
            # builds its convection rows there)
            start_norm = float(xp.linalg.norm(self._linear_residual(iterate - fixed_values)))
            direction = unknown - iterate
            solved = unknown[cells].astype(np.float64) + self.T0
            enthalpy_step = enthalpy_slope * (solved - temperature)   # Newton direction of H on the phase cells
            step_scale = 1.0
            while True:
                trial = iterate + step_scale * direction
                target = enthalpy + step_scale * enthalpy_step
                recovered = invert_phase_enthalpy(target, start_temperature, start_fraction, heat_capacity, latent,
                                                  centre, width, trial[cells].astype(np.float64) + self.T0, xp)
                trial[cells] = (recovered - self.T0).astype(dtype)
                change = float(xp.max(xp.abs(recovered - temperature) / width))
                if step_scale == 1.0 and change <= PHASE_TOLERANCE:   # converged: the full step barely moves
                    break
                residual = self._linear_residual(trial - fixed_values)
                recovered_fraction, _ = phase_fraction(recovered, centre, width, xp)
                recovered_enthalpy = (heat_capacity * (recovered - start_temperature)
                                      + latent * (recovered_fraction - start_fraction))
                linearised = enthalpy + enthalpy_slope * (recovered - temperature)
                residual[cells] += (storage * (recovered_enthalpy - linearised)).astype(dtype)
                if float(xp.linalg.norm(residual)) < start_norm or step_scale <= PHASE_MIN_STEP_SCALE:
                    break
                step_scale *= 0.5
            xp.copyto(iterate, trial)
            xp.copyto(unknown, trial)
            temperature = recovered
            if iteration:
                self.phase_iterations += 1
            if step_scale == 1.0 and change <= PHASE_TOLERANCE:
                return
        self.runtime_warnings.append(phase_unconverged(self.name, self.time, change))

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
        capacity_over_dt = heat_capacity / time_step
        if self._phase_capacity is not None:   # the latent part rho V L d alpha / dT of the current phase iterate
            cells, latent_capacity = self._phase_capacity
            capacity_over_dt.reshape(-1)[cells] += (latent_capacity / time_step).astype(dtype)
        return capacity_over_dt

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
