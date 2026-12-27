"""pressure_acoustics_transient on triangle meshes (PressureAcousticsTransientPhysics): the second-order acoustic wave
equation of a fluid by real Lagrange P1 / P2 (planar or axisymmetric (r, z)), stepped by the implicit Newmark
average-acceleration scheme (unconditionally stable, no numerical damping) or the explicit central difference on the
lumped P1 mass (CFL-limited); time-signal sources (signals.Signal), impedance walls as a damping matrix, rigid
obstacles, held pressures, an initial pressure field, point pressure probes and an exact discrete energy balance.
Assembly in host numpy / scipy; steps there too or on the device (transient_device); the per-element state on the
Domain's xp, published on read. The mesh-kind specifics (dof maps, assembly, boundary entities, point location,
centroid reads) are methods that solver_transient_fem3d overrides for tetrahedra."""
# Equation: (1 / (rho c^2)) p_tt - div(grad p / rho) = q_t (q volume source rate per volume; a point source Q(t)
# delta: the load dQ/dt phi_i(x0); axisymmetric / 2 pi: the per-radian weak form of fem.harmonic.RING_ANGLE).
# Semi-discrete M p'' + C p' + K p = f: M = int phi phi / (rho c^2), K = int grad phi . grad phi / rho (x r
# axisymmetric), C = sum over impedance walls of int phi phi / Z ds (p = Z v_n,out: n_out . grad p / rho = -p_t / Z, the
# time-domain twin of the harmonic Robin -j omega p / Z; Z default rho c of the adjacent fluid element, the first-order
# absorber, exact at normal incidence), f = loads: vibrating walls int phi a_in ds (n_out . grad p / rho = a_in, the
# inward normal acceleration; a given velocity enters by its exact derivative), point sources. Held dofs (sound soft
# p = 0, prescribed_pressure p = s(t)): the later feature wins a shared dof; outer faces default to sound hard.
# Newmark (beta 1/4, gamma 1/2) over the active dofs, the held dofs c following the same kinematics as the free ones f
# (their a, v from the recursion with p_c(t) given, started from the signal's exact derivatives): A = c0 M_ff + c3 C_ff +
# K_ff factorised once per step size by the 'linear' role, rhs = f_f(t + dt) + M_f.(c0 p + c1 v + c2 a) + C_f.(c3 p +
# c4 v + c5 a) - A_fc p_c(t + dt); the initial a_f from one M_ff solve (skipped when the start is at rest).
# Explicit: M_L (row sums of the P1 mass, all > 0) and C_L lumped, (M_L / dt^2 + C_L / (2 dt)) p+ = f(t) - K p + 2 M_L
# / dt^2 p - (M_L / dt^2 - C_L / (2 dt)) p-; dt <= courant x 2 / sqrt(max_i sum_j |K_ij| / M_L,ii) (Gershgorin bounds
# lambda_max(M_L^-1 K) from above, so the limit is safe); a step longer than the scheme's own runs equal sub-steps.
# Energy (ConservationSolver 'acoustic_energy_balance'): Newmark keeps E = 1/2 v.M v + 1/2 p.K p exactly up to the
# work dt v_bar.(f_bar + r_bar) of the averaged loads and held-dof reactions r minus the damping dt v_bar.C v_bar; the
# central difference the staggered E = 1/2 v+.M_L v+ + 1/2 p.K p+ with w = (p+ - p-) / 2: work w.(f + r) minus
# w.C_L w / dt. Tallied per step on boundary-sized terms; E itself is formed only when read.
# Velocity v = -(1 / rho) grad int_0^t p dt' (the fluid at rest at t = 0): the running trapezoid integral of p,
# differentiated at the element centroids on read.
# Device steps (_device_stepper decides, transient_device runs them): the gpu backend's explicit scheme, and its Newmark
# scheme while the 'linear' role's factor is a cuDSS one; a structure coupling and every other factor step on the host
# (_newmark_step, _explicit_step: also the reference the device steps reproduce to round-off). While a stepper holds the
# state the host vectors named in _stale are out of date: a reader calls _host_state(names) first, a writer
# _adopt_host_state (the next device step then uploads them).
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import DTYPE, TRIANGLE_MESH
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver
from ...fem.assembly import assemble_edge_load, assemble_edge_mass, assemble_mass, assemble_stiffness
from ...fem.diffusion import window_face_edges
from ...fem.dofs import lagrange_dofs
from ...fem.elements import lagrange_basis, lagrange_values
from ...fem.harmonic import FACES_2D, RING_ANGLE
from ...fem.renderer import FEMFieldRenderer
from ...fem.sampling import Location, evaluate, locator
from ...solvers.cudss_factor import is_cudss_factor
from .solver_harmonic_fem import ACOUSTIC_HARMONIC_SCHEMA

SCHEMES = ('newmark', 'explicit')
TRANSIENT_BOUNDARY_KINDS = ('hard', 'soft', 'pressure', 'impedance', 'motion')
MOTION_QUANTITIES = ('velocity', 'acceleration')
NEWMARK_BETA, NEWMARK_GAMMA = 0.25, 0.5   # average acceleration: unconditionally stable, energy conserving
STEP_RTOL = 1e-12          # relative difference of two step sizes that still counts as the factorised one
SUBSTEP_RTOL = 1e-9        # a step up to this much over the scheme's own runs as one step
STATE_NAMES = ('p',)       # per-element centroid pressure (D12)
STATE_VECTORS = ('_p', '_v', '_a', '_p_prev', '_integral')   # host float64 per active dof (_p_prev: explicit only)
THREE_D_ONLY_FIELDS = ('v_z',)


def _velocity_info(name, label):
    return FieldInfo(name, label, unit='m/s', signed=True, cmap='RdBu_r', parity=f"polar_{name.split('_')[1]}")


FIELD_INFOS = {
    'p': FieldInfo('p', 'Sound pressure', unit='Pa', signed=True, cmap='RdBu_r', primary=True, parity='scalar'),
    'p_abs': FieldInfo('p_abs', 'Sound pressure magnitude', unit='Pa', cmap='viridis'),
    'v_abs': FieldInfo('v_abs', 'Particle velocity magnitude', unit='m/s', cmap='viridis'),
    'v_x': _velocity_info('v_x', 'Particle velocity x (axisymmetric: r)'),
    'v_y': _velocity_info('v_y', 'Particle velocity y (axisymmetric: z)'),
    'v_z': _velocity_info('v_z', 'Particle velocity z (3D)'),
    'rho': FieldInfo('rho', 'Density', unit='kg/m^3', cmap='cividis'),
    'sound_speed': FieldInfo('sound_speed', 'Sound speed', unit='m/s', cmap='cividis'),
}


def _host(array) -> np.ndarray:
    return np.asarray(to_host(array), dtype=np.float64)


def _copied(value):
    """A copy of a numpy array, other values as they are (solution_state scalars)."""
    return value.copy() if isinstance(value, np.ndarray) else value


def newmark_constants(dt) -> tuple:
    """(c0, ..., c5) of step dt: a+ = c0 (p+ - p) - c1 v - c2 a, C-side predictor c3 p + c4 v + c5 a (module header)."""
    beta, gamma = NEWMARK_BETA, NEWMARK_GAMMA
    c0, c1, c2 = 1.0 / (beta * dt * dt), 1.0 / (beta * dt), 0.5 / beta - 1.0
    c3, c4, c5 = gamma / (beta * dt), gamma / beta - 1.0, dt * (0.5 * gamma / beta - 1.0)
    return c0, c1, c2, c3, c4, c5


@dataclass(frozen=True, eq=False)
class TransientBoundary:
    """One boundary feature: target = outer face name or int64 mesh edges, kind (TRANSIENT_BOUNDARY_KINDS), signal
    (pressure: the held p(t); motion: the inward normal velocity or acceleration), quantity (motion: MOTION_QUANTITIES),
    impedance [Pa s/m] (None: rho c of the adjacent fluid)."""
    target: object
    kind: str
    signal: object = None
    quantity: str = 'velocity'
    impedance: object = None

    def __post_init__(self):
        if self.kind not in TRANSIENT_BOUNDARY_KINDS:
            raise ValueError(f"boundary kind must be one of {', '.join(TRANSIENT_BOUNDARY_KINDS)}, got {self.kind!r}")
        if self.kind in ('pressure', 'motion') and self.signal is None:
            raise ValueError(f'a {self.kind} boundary needs a time signal')
        if self.kind == 'motion' and self.quantity not in MOTION_QUANTITIES:
            raise ValueError(f"motion quantity must be one of {', '.join(MOTION_QUANTITIES)}, got {self.quantity!r}")
        if self.impedance is not None and not float(self.impedance) > 0.0:
            raise ValueError(f'impedance must be > 0 Pa s/m, got {self.impedance!r}')


@dataclass(frozen=True, eq=False)
class _Load:
    """A load vector on the active dofs: ids (unique active positions), values, its signal and the derivative order
    of that signal that scales it (0 the value, 1 ds/dt)."""
    ids: np.ndarray
    values: np.ndarray
    signal: object
    order: int


class PressureAcousticsTransientPhysics(PhysicsSolver):
    """Time-domain pressure acoustics on a fem.domain.TriangleDomain (module header): boundaries, obstacles, point
    sources, initial pressures and probes are recorded by the definition callbacks; the operators are assembled at
    finalize (and after a material change); every step(t, dt) advances the scheme by dt in equal sub-steps of at most
    dt_limit()."""

    name = 'pressure_acoustics_transient'
    type_label = 'pressure_acoustics_transient'
    material_schema = dict(ACOUSTIC_HARMONIC_SCHEMA)
    coordinate_grids = ('cartesian',)
    conformal_locator = None
    grid_kind = TRIANGLE_MESH
    dimensions = 2
    faces = FACES_2D
    _device_steps_allowed = True   # False (self-tests, profilers; set before the build): the host route on the gpu too

    def __init__(self, domain, order=1, linear_solver=None, *, axisymmetric=False, scheme='newmark',
                 time_step=1e-5, courant=0.9):
        if axisymmetric and self.dimensions != 2:
            raise ValueError(f'{self.type_label}: a 3D model has no axisymmetric geometry (it is solved in full)')
        if order not in (1, 2):
            raise ValueError(f'{self.type_label}: element order must be 1 (linear) or 2 (quadratic), got {order!r}')
        if scheme not in SCHEMES:
            raise ValueError(f"{self.type_label}: scheme must be one of {', '.join(SCHEMES)}, got {scheme!r}")
        if scheme == 'explicit' and order != 1:
            raise ValueError(f'{self.type_label}: the explicit scheme lumps the P1 mass (P2 row sums are not '
                             'positive): use discretization linear, or the newmark scheme')
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label}: time_step must be a finite number > 0 s, got {time_step!r}')
        if not 0.0 < courant <= 1.0:
            raise ValueError(f'{self.type_label}: courant must lie in (0, 1], got {courant!r}')
        if scheme == 'newmark' and linear_solver is None:
            raise ValueError(f"{self.type_label}: the newmark scheme needs the 'linear' sparse_direct role")
        self.order = int(order)
        self.linear_solver = linear_solver
        self._axisymmetric = bool(axisymmetric)
        self.scheme = scheme
        self.time_step = float(time_step)
        self.courant = float(courant)
        self.finalize_notes = []
        self.prepare(domain)

    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register rho / sound_speed, allocate the per-element state and clear every feature record; the operators
        are built at finalize."""
        if domain.grid_kind != self.grid_kind:
            raise ValueError(f'{self._label()}: needs a {self.grid_kind} mesh, got {domain.grid_kind}')
        self._drop_stepper()
        self._release_factors()
        self.domain = domain
        self.xp = domain.xp
        self.mesh = domain.mesh
        domain.materials.add_properties(self.material_schema)
        self.full, self.element_map = self._dof_maps()
        self.fields = {name: self.xp.zeros(self.mesh.n_elements, dtype=DTYPE) for name in STATE_NAMES}
        self.boundaries = []
        self.obstacle = np.zeros(self.mesh.n_elements, dtype=bool)
        self.point_sources = []          # (point (dimensions,), Signal of the volume flow rate Q(t))
        self.initial_pressures = []      # (element mask, number or f(points (n, dimensions)) -> (n,))
        self.probes = []                 # (FieldProbe, point, element)
        self.structure_coupling = None   # structure_coupling_transient.TransientStructureCoupling (steps both)
        self.__dict__.pop('advance_ticks', None)   # add_structure_coupling's None
        self._probe_rows = None          # transient_device.PressureProbeRows (device steps allowed at the build)
        self._built = False
        self._dirty = True
        self.time = 0.0
        self.n_steps = 0
        self.n_substeps = 0
        self.n_device_substeps = 0
        self._n_dropped_step_graphs = 0  # graphs of the steppers dropped so far
        self.n_rebuilds = 0
        self.n_assemblies = 0
        self.assembly_seconds = 0.0
        self.explicit_time_step = None   # [s] the CFL limit of the explicit scheme (built)
        self._state_revision = 0
        self._published_revision = -1
        self._velocity_cache = None
        self._balance_broken = ''        # why the energy tallies no longer hold ('' while they do)

    def _release_factors(self) -> None:
        """Release the kept Newmark / mass factors (cuDSS and MUMPS / PARDISO hold memory outside the pools)."""
        for attribute in ('_factor', '_mass_factor'):
            factor = getattr(self, attribute, None)
            setattr(self, attribute, None)
            release = getattr(factor, 'release', None)
            if release is not None:
                release()
        self._factored_dt = None

    def finalize(self) -> None:
        """Assemble the operators and set the initial state at t = 0 (fails on fluid elements without rho / c)."""
        self._build()
        self._initialize(0.0)
        parts = [f"P{self.order} {'tetrahedra' if self.dimensions == 3 else 'triangles'}, {self._n_active:,} active "
                 f'dofs ({self._held.size:,} held)']
        if self.scheme == 'explicit':
            parts.append(f'explicit central difference, CFL dt {self.explicit_time_step:.4g} s (courant '
                         f'{self.courant:g}), stepping by {self.dt_limit():.4g} s')
        else:
            parts.append(f'implicit Newmark (average acceleration), dt {self.time_step:.4g} s')
        if self._damping is not None:
            parts.append('impedance damping')
        if self.structure_coupling is not None:   # the solid's step hook set before any physics steps
            self.structure_coupling.bind()
            parts.append(f"structure-coupled with '{self.structure_coupling.solid_name}' (one monolithic Newmark "
                         'system)')
        self.finalize_notes = ['; '.join(parts)]

    def materials_changed(self, names) -> None:
        if set(names) & set(self.material_schema):
            self._dirty = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Advance from t by dt (finite) in equal sub-steps of at most dt_limit(); probes record every sub-step."""
        if self.structure_coupling is not None:   # both physics in one monolithic system (sub-steps and probes there)
            self._check_step(dt)
            if self._dirty and self.structure_coupling._state is not None:
                raise ValueError(f'{self._label()}: a material changed during a structure-coupled run: not supported '
                                 '(the coupled operators are built once)')
            self.structure_coupling.advance_to((self.time if t is None else float(t)) + dt)
            self.n_steps += 1
            self._state_revision += 1
            self._velocity_cache = None
            return
        t = self.time if t is None else float(t)
        count = self._substep_count(dt)
        sub_dt = dt / count
        self._advance_scheme(t, sub_dt, [t + (index + 1) * sub_dt for index in range(count)])
        self._steps_done(1)

    def advance_ticks(self, n_ticks, t, dt, stop_time=math.inf) -> tuple:
        """The runner hand-off (coupling sub file): step(t, dt) per tick while fewer than n_ticks ran and t < stop_time;
        returns (ticks run, t after them). Ticks without sub-steps go to the scheme in one call (the device's multi-step
        graphs)."""
        ends = []
        end = t
        while len(ends) < n_ticks and end < stop_time:
            end = end + dt
            ends.append(end)
        if not ends:
            return 0, t
        if self._substep_count(dt) == 1:
            self._advance_scheme(float(t), dt, ends)
            self._steps_done(len(ends))
        else:
            for start in (t, *ends[:-1]):
                self.step(start, dt)
        return len(ends), end

    def _check_step(self, dt) -> None:
        if dt is None or not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f'{self._label()} steps in time only (a time_dependent study): got dt = {dt!r}')

    def _substep_count(self, dt) -> int:
        """Equal sub-steps of at most dt_limit() in a step of dt (operators of changed materials rebuilt first)."""
        self._check_step(dt)
        if self._dirty:
            self._rebuild_keeping_state()
        return max(1, int(math.ceil(dt / self.dt_limit() - SUBSTEP_RTOL)))

    def _advance_scheme(self, t, dt, end_times) -> None:
        """Scheme steps of dt from t ending at end_times, a probe sample after each: on the device or, one by one, on
        the host."""
        self.time = t
        stepper = self._device_stepper(dt)
        if stepper is not None:
            self._stale = set(stepper.names)
            stepper.advance(t, end_times)
            self.time = end_times[-1]
            self.n_substeps += len(end_times)
            self.n_device_substeps += len(end_times)
            return
        advance = self._newmark_step if self.scheme == 'newmark' else self._explicit_step
        for end_time in end_times:
            advance(self.time, dt)
            self.time = end_time
            self.n_substeps += 1
            self._record_probes()

    def _steps_done(self, count) -> None:
        self.n_steps += count
        self._state_revision += 1
        self._velocity_cache = None

    # --- device steps (transient_device; module header) ------------------------
    def _device_steps_possible(self) -> bool:
        """Whether steps of this physics may run on the device at all: the gpu backend, not switched off and no
        structure coupling (its monolithic system steps on the host)."""
        return self.xp is not np and self._device_steps_allowed and self.structure_coupling is None

    def _device_stepper(self, dt):
        """The transient_device stepper of step dt holding the state, or None: the host route. The one place that
        decides: _device_steps_possible, the probes sampled by a device table (bound at the build), and for the newmark
        scheme a cuDSS factor of the step matrix (any other factor solves on the host)."""
        if not self._device_steps_possible() or (self.probes and self._probe_rows is None):
            self._leave_device()
            return None
        from .transient_device import ExplicitDeviceStepper, NewmarkDeviceStepper
        if self._stepper is not None and abs(dt - self._stepper.dt) > STEP_RTOL * self._stepper.dt:
            self._leave_device()
            self._drop_stepper()
        if self.scheme == 'newmark':
            self._factor_newmark(dt)
            if not is_cudss_factor(self._factor):
                self._leave_device()
                return None
        elif not self._device_current:
            self._restart_leapfrog(dt)
        if self._stepper is None:
            self._stepper = (NewmarkDeviceStepper(self, self._factored_dt) if self.scheme == 'newmark'
                             else ExplicitDeviceStepper(self, dt))
        if not self._device_current:
            self._stepper.push(self)
            self._device_current = True
        return self._stepper

    def _host_state(self, *names) -> None:
        """Bring the named host values (STATE_VECTORS, 'tallies', 'sources'; none named: all) up to date with the
        device: one transfer per stale vector, nothing for a current one."""
        wanted = self._stale.intersection(names) if names else set(self._stale)
        if wanted:
            self._stepper.pull(self, sorted(wanted))
            self._stale -= wanted

    def _adopt_host_state(self) -> None:
        """The host vectors are the state from now on (set, restored or stepped there)."""
        self._stale = set()
        self._device_current = False

    def _leave_device(self) -> None:
        """The device state back to the host for a step there."""
        self._host_state()
        self._adopt_host_state()

    def _drop_stepper(self) -> None:
        """Forget the device stepper and its state (read what is still needed through _host_state first)."""
        stepper = getattr(self, '_stepper', None)
        if stepper is not None:
            self._n_dropped_step_graphs += stepper.n_step_graphs
        self._stepper = None
        self._adopt_host_state()

    def dt_limit(self) -> float:
        """Newmark: time_step; explicit: min(time_step, the CFL step of the built mesh)."""
        if self.scheme == 'newmark':
            return self.time_step
        if self.explicit_time_step is None:
            self._build()
        return min(self.time_step, self.explicit_time_step)

    def state(self) -> dict:
        self._publish()
        state = dict(self.fields)
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def set_conformal_boundaries(self, locator) -> None:
        """solver_defaults.conformal_boundaries: nothing to do (the elements follow the drawn outlines)."""

    @property
    def geometry_order(self) -> int:
        return 1 if self.order == 1 else 2

    @property
    def axisymmetric(self) -> bool:
        return self._axisymmetric

    @property
    def ring_angle(self) -> float:
        return 2.0 * math.pi

    def _ring(self) -> float:
        return RING_ANGLE if self._axisymmetric else 1.0

    def work_counters(self) -> dict:
        """Steps (study calls), sub-steps (scheme steps), those run on the device and the step graphs captured for them,
        operator assemblies (the build and rebuilds after material changes), rebuilds and assembly_seconds (the operator
        build wall time; factorisations and solves are the 'linear' role's record)."""
        step_graphs = self._n_dropped_step_graphs
        if self._stepper is not None:
            step_graphs += self._stepper.n_step_graphs
        counters = {'steps': self.n_steps, 'substeps': self.n_substeps, 'device_substeps': self.n_device_substeps,
                    'step_graphs': step_graphs, 'assemblies': self.n_assemblies, 'rebuilds': self.n_rebuilds,
                    'assembly_seconds': self.assembly_seconds}
        if self.structure_coupling is not None:   # monolithic steps / factorisations / seconds (host, this physics)
            counters.update(self.structure_coupling.counters())
        return counters

    # --- definition API -----------------------------------------------------
    def add_boundary(self, target, kind, signal=None, quantity='velocity', impedance=None) -> None:
        """Boundary condition on an outer face (name) or mesh edges (TRANSIENT_BOUNDARY_KINDS)."""
        if isinstance(target, str):
            if target not in self.faces:
                raise ValueError(f"{self._label()}: unknown face {target!r}; expected one of {', '.join(self.faces)}")
        else:
            target = np.unique(np.asarray(target, dtype=np.int64))
        self.boundaries.append(TransientBoundary(target, kind, signal, quantity, impedance))
        self._dirty = True

    def add_obstacle(self, mask) -> None:
        """Make the masked elements a rigid obstacle (left out: no pressure inside, a sound-hard outline)."""
        self.obstacle |= self._element_mask(mask, 'obstacle')
        self._dirty = True

    def add_structure_coupling(self, coupling) -> None:
        """A TransientStructureCoupling: its selected solid domains leave the fluid (rigid obstacles of the fluid
        alone), both physics step in one monolithic Newmark system (bound at finalize); one per physics, newmark only."""
        if self.structure_coupling is not None:
            raise ValueError(f'{self._label()}: one structure_coupling per physics')
        if self.scheme != 'newmark':
            raise ValueError(f'{self._label()}: a structure coupling needs the newmark scheme (the coupled mass is not '
                             'lumped)')
        coupling.acoustics = self
        self.structure_coupling = coupling
        # no runner hand-off: the solid shows and records its state per tick, after this step (the fluid may not run a
        # chunk ahead)
        self.advance_ticks = None
        self.add_obstacle(coupling.members)

    @property
    def fluid_elements(self) -> np.ndarray:
        """Bool per element: an active fluid element of the build."""
        if not self._built:
            self._build()
        return self._active

    def add_point_source(self, point, signal) -> None:
        """Volume source of flow rate Q(t) = signal [m^3/s; planar m^2/s per metre; axisymmetric the whole ring] at a
        point [m] (in a fluid element: checked at the build)."""
        self.point_sources.append((np.asarray(point, dtype=np.float64).reshape(self.dimensions), signal))
        self._dirty = True

    def add_initial_pressure(self, mask, value) -> None:
        """p(t = 0) [Pa] on the dofs of the masked elements: a number or f(points (n, d)) -> (n,) at the dof points
        (later features win shared dofs; p_t(0) = 0)."""
        self.initial_pressures.append((self._element_mask(mask, 'initial pressure'), value))
        self._dirty = True

    def add_pressure_probe(self, point) -> FieldProbe:
        """Record p at a point [m] (its element's Lagrange interpolant; 0 in a rigid obstacle) at t = 0 and after every
        sub-step."""
        point = np.asarray(point, dtype=np.float64).reshape(self.dimensions)
        element, _ = self._locate(point)
        probe = FieldProbe(len(self.probes), 0, 'p')
        self.probes.append((probe, point, element))
        self._dirty = True
        return probe

    def _element_mask(self, mask, what) -> np.ndarray:
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.size != self.mesh.n_elements:
            raise ValueError(f'{self._label()}: {what} mask has {mask.size} values, expected one per element '
                             f'({self.mesh.n_elements})')
        return mask

    # --- build -----------------------------------------------------------------
    def _build(self) -> None:
        """Coefficients from rho / sound_speed, K, M, C on the active dofs, held dofs, loads, probes and (explicit)
        the lumped operators and the CFL step; timed into assembly_seconds. The stepping state is the caller's to set
        (_initialize, _rebuild_keeping_state)."""
        started = time.perf_counter()
        self._drop_stepper()
        self._release_factors()
        materials = self.domain.materials
        rho, speed = _host(materials.rho), _host(materials.sound_speed)
        window = self._window_elements()
        fluid = np.isfinite(rho) & np.isfinite(speed) & (rho > 0.0) & (speed > 0.0)
        active = window & ~self.obstacle
        if not active.any():
            raise ValueError(f'{self._label()}: no fluid element is left (every element is a rigid obstacle)')
        missing = active & ~fluid
        if missing.any():
            raise ValueError(f'{self._label()}: {int(missing.sum()):,} of the {int(active.sum()):,} fluid elements '
                             'have no density rho > 0 or sound_speed > 0: give every fluid region a material with both '
                             '(air 1.2 kg/m^3, 343 m/s; water 998, 1480), or select solid regions as rigid_obstacle')
        safe_rho, safe_speed = np.where(active, rho, 1.0), np.where(active, speed, 1.0)
        self._rho, self._active = rho, active
        self._impedance_z = np.where(active, safe_rho * safe_speed, 0.0)
        a = np.where(active, 1.0 / safe_rho, 0.0)
        m = np.where(active, 1.0 / (safe_rho * safe_speed ** 2), 0.0)
        full = self.full
        active_full = np.zeros(full.n_dofs, dtype=bool)
        active_full[full.element_dofs[active].ravel()] = True
        ids = np.flatnonzero(active_full)
        position = np.full(full.n_dofs, -1, dtype=np.int64)
        position[ids] = np.arange(ids.size)
        self._ids, self._position, self._n_active = ids, position, int(ids.size)
        stiffness_full, mass_full = self._assemble_operators(a, m, active)
        stiffness = stiffness_full.tocsr()[ids][:, ids].tocsr()
        mass = mass_full.tocsr()[ids][:, ids].tocsr()
        held_group, groups, damping_full, loads = self._apply_boundaries(position)
        for point, signal in self.point_sources:
            loads.append(self._point_load(point, signal, position))
        self._damping = None if damping_full is None else damping_full.tocsr()[ids][:, ids].tocsr()
        self._loads = loads
        held = np.flatnonzero(held_group >= 0)
        free = np.flatnonzero(held_group < 0)
        if not free.size:
            raise ValueError(f'{self._label()}: every active dof is held (sound_soft / prescribed_pressure): nothing '
                             'to solve')
        self._held, self._free = held, free
        self._held_signals = groups                  # per group: Signal or None (sound soft)
        self._held_group = held_group[held]
        self._stiffness, self._mass = stiffness, mass
        self._stiffness_held = stiffness[held] if held.size else None
        self._mass_held = mass[held] if held.size else None
        self._damping_held = self._damping[held] if (held.size and self._damping is not None) else None
        self._mass_free_rows = mass[free]
        self._damping_free_rows = None if self._damping is None else self._damping[free]
        self._probe_maps()
        if self.scheme == 'explicit':
            self._lump()
        self._initial_nodal = self._initial_values(ids)
        self._built, self._dirty = True, False
        self.n_assemblies += 1
        self.assembly_seconds += time.perf_counter() - started

    def _apply_boundaries(self, position) -> tuple:
        """(held group per active dof (-1 free), held signals per group, C (full numbering) or None, loads) of the
        boundaries in feature order: outer faces on their window entities (edges / faces; the last feature per face
        only), object entities as given."""
        n_active = self._n_active
        held_group = np.full(n_active, -1, dtype=np.int64)
        groups, loads = [], []
        damping = None
        last_on_face = {boundary.target: index for index, boundary in enumerate(self.boundaries)
                        if isinstance(boundary.target, str)}
        for index, boundary in enumerate(self.boundaries):
            if isinstance(boundary.target, str):
                if last_on_face[boundary.target] != index:
                    continue
                edges = self._window_face_entities(boundary.target)
            else:
                edges = boundary.target
            if not len(edges) or boundary.kind == 'hard':
                continue
            if boundary.kind in ('soft', 'pressure'):
                dofs = position[self._entity_dofs(edges)]
                dofs = dofs[dofs >= 0]
                held_group[dofs] = len(groups)
                groups.append(boundary.signal if boundary.kind == 'pressure' else None)
            elif boundary.kind == 'impedance':
                term = self._entity_mass(edges, self._impedance_damping(edges, boundary.impedance))
                damping = term if damping is None else damping + term
            else:   # motion: int phi a_in ds; a given velocity enters by its derivative
                vector = self._entity_load(edges)
                loads.append(self._compact_load(vector, position, boundary.signal,
                                                1 if boundary.quantity == 'velocity' else 0))
        return held_group, groups, damping, loads

    def _impedance_damping(self, edges, impedance):
        """1 / Z: a number for a given impedance, else per mesh entity (edge / face) 1 / (rho c) of its adjacent fluid
        element."""
        if impedance is not None:
            return 1.0 / float(impedance)
        edges = np.asarray(edges, dtype=np.int64)
        pairs = self._entity_pairs(edges)
        first, second = pairs[:, 0], pairs[:, 1]
        second_active = (second >= 0) & self._active[np.maximum(second, 0)]
        element = np.where(self._active[first], first, np.where(second_active, second, -1))
        damping = np.zeros(self._n_entities())
        touching = element >= 0
        damping[edges[touching]] = 1.0 / self._impedance_z[element[touching]]
        return damping

    def _compact_load(self, vector, position, signal, order) -> _Load:
        """_Load of a full-numbering vector: its nonzero entries on active dofs (off-fluid entries dropped)."""
        nonzero = np.flatnonzero(vector)
        kept = position[nonzero]
        inside = kept >= 0
        return _Load(kept[inside], np.asarray(vector[nonzero[inside]], dtype=np.float64), signal, order)

    def _point_load(self, point, signal, position) -> _Load:
        """dQ/dt phi_i(x0) (/ 2 pi axisymmetric) on the dofs of the containing fluid element."""
        element, reference = self._locate(point)
        if not self._active[element]:
            raise ValueError(f'{self._label()}: point source at {tuple(float(item) for item in point)} m lies outside '
                             'the fluid (in a rigid obstacle or a non-fluid element)')
        basis = self._basis_at(reference)
        return _Load(position[self.full.element_dofs[element]], np.asarray(basis, dtype=np.float64) / self._ring(),
                     signal, 1)

    # --- mesh-kind hooks (triangles here; solver_transient_fem3d: tetrahedra) ------------------------------------
    def _dof_maps(self) -> tuple:
        """(Lagrange map of the order, P0 element map) over the whole mesh."""
        return (lagrange_dofs(self.mesh, self.order, geometry_order=self.geometry_order),
                lagrange_dofs(self.mesh, 0, geometry_order=self.geometry_order))

    def _window_elements(self) -> np.ndarray:
        """Bool per element: inside the physical window (not a PML ring element)."""
        return self.mesh.pml_faces == 0

    def _assemble_operators(self, a, m, active) -> tuple:
        """Full-numbering (K, M) of int a grad phi . grad phi and int m phi phi over the active elements (x r
        axisymmetric)."""
        return (assemble_stiffness(self.full, a, axisymmetric=self._axisymmetric, elements=active),
                assemble_mass(self.full, m, axisymmetric=self._axisymmetric, elements=active))

    def _window_face_entities(self, face) -> np.ndarray:
        """Mesh edges of the window side of an outer face."""
        return window_face_edges(self.mesh, face)

    def _entity_dofs(self, entities) -> np.ndarray:
        """Full-numbering dofs with a trace on the mesh edges."""
        return self.full.edge_dofs(entities)

    def _entity_mass(self, entities, coefficient):
        """Full-numbering CSR of int c phi phi ds over mesh edges (c a number or per mesh edge)."""
        return assemble_edge_mass(self.full, entities, coefficient, axisymmetric=self._axisymmetric)

    def _entity_load(self, entities) -> np.ndarray:
        """Full-numbering int phi ds over mesh edges."""
        return assemble_edge_load(self.full, entities, 1.0, degree=self.order + 2 + int(self._axisymmetric),
                                  axisymmetric=self._axisymmetric)

    def _entity_pairs(self, entities) -> np.ndarray:
        """(k, 2) elements on either side of mesh edges (-1: none)."""
        return self.mesh.edge_elements[np.asarray(entities, dtype=np.int64)]

    def _n_entities(self) -> int:
        return int(self.mesh.n_edges)

    def _basis_at(self, reference) -> np.ndarray:
        """(n_local,) Lagrange basis of the order at one reference point."""
        return lagrange_values(self.order, np.asarray(reference, dtype=np.float64)[None, :])[0]

    def _centroid_basis(self) -> np.ndarray:
        return lagrange_basis(self.order, np.array([[1.0 / 3.0, 1.0 / 3.0]]))[0][0]

    def _centroid_gradients(self, coefficients) -> np.ndarray:
        """(n_elements, 2) gradients of a full-numbering field at the element centroids (NaN-free)."""
        count = self.mesh.n_elements
        location = Location(np.arange(count, dtype=np.int64), np.full((count, 2), 1.0 / 3.0))
        _, gradients = evaluate(self.full, coefficients, location=location, gradient=True)
        return np.nan_to_num(gradients)

    def _energy_unit(self) -> str:
        return 'J per radian' if self._axisymmetric else 'J per metre of depth'

    def _locate(self, point) -> tuple:
        location = locator(self.mesh, self.geometry_order).locate(np.asarray(point, dtype=np.float64).reshape(1, 2))
        element = int(location.element[0])
        if element < 0:
            raise ValueError(f'{self._label()}: point {tuple(float(value) for value in point)} m lies outside the mesh')
        return element, np.asarray(location.reference[0], dtype=np.float64)

    def _probe_maps(self) -> None:
        """Active positions (n_probes, local) and Lagrange weights of the probes (weights 0 in inactive elements); where
        steps may run on the device their samples go to one device table from the first build on."""
        count, local = len(self.probes), self.full.n_local
        positions = np.zeros((count, local), dtype=np.int64)
        weights = np.zeros((count, local))
        for index, (_, point, element) in enumerate(self.probes):
            if not self._active[element]:
                continue
            _, reference = self._locate(point)
            positions[index] = self._position[self.full.element_dofs[element]]
            weights[index] = self._basis_at(reference)
        self._probe_positions, self._probe_weights = positions, weights
        if self._probe_rows is None and count and self._device_steps_possible() and not self.n_substeps:
            from .transient_device import PressureProbeRows
            self._probe_rows = PressureProbeRows(self.xp)
        if self._probe_rows is not None:
            self._probe_rows.bind([probe for probe, _, _ in self.probes], positions, weights)

    def _initial_values(self, ids) -> np.ndarray:
        """p(0) on the active dofs from the initial_pressure features (later wins), 0 elsewhere."""
        values = np.zeros(ids.size)
        if not self.initial_pressures:
            return values
        points = None
        for mask, value in self.initial_pressures:
            dofs = self._position[np.unique(self.full.element_dofs[mask & self._active].ravel())]
            dofs = dofs[dofs >= 0]
            if not dofs.size:
                continue
            if callable(value):
                if points is None:
                    points = self.full.dof_points()[ids]
                values[dofs] = np.asarray(value(points[dofs]), dtype=np.float64).reshape(dofs.size)
            else:
                values[dofs] = float(value)
        if not np.isfinite(values).all():
            raise ValueError(f'{self._label()}: the initial pressure is not finite at every dof')
        return values

    def _lump(self) -> None:
        """Lumped P1 mass / damping (row sums) and the Gershgorin CFL step over the free dofs."""
        lumped = np.asarray(self._mass.sum(axis=1)).ravel()
        free = self._free
        if not (lumped[free] > 0.0).all():
            raise ValueError(f'{self._label()}: a lumped mass row is not positive (P1 row sums must be): degenerate '
                             'elements?')
        self._lumped_mass = lumped
        self._lumped_damping = (np.zeros(self._n_active) if self._damping is None
                                else np.asarray(self._damping.sum(axis=1)).ravel())
        row_bound = np.asarray(abs(self._stiffness).sum(axis=1)).ravel()[free] / lumped[free]
        bound = float(row_bound.max())
        if not bound > 0.0:
            raise ValueError(f'{self._label()}: the stiffness has no free row (nothing propagates)')
        self.explicit_time_step = self.courant * 2.0 / math.sqrt(bound)

    def _rebuild_keeping_state(self) -> None:
        """A material change during the run: rebuild the operators and carry p, v, a and the pressure integral over
        on the full numbering (the energy tallies stop holding)."""
        if not self._built:
            self._build()
            self._initialize(self.time)
            return
        self._host_state()
        carried = {name: self._to_full(getattr(self, name)) for name in STATE_VECTORS
                   if getattr(self, name, None) is not None}
        self._build()
        for name, values in carried.items():
            setattr(self, name, values[self._ids])
        self._held_kinematics(self.time, initial=False)
        self._load_now = self._load(self.time)
        if self.scheme == 'newmark':
            self._reaction = self._held_reaction(self._p, self._v, self._a, self._load_now)
        self.n_rebuilds += 1
        self._balance_broken = 'the operators were rebuilt during the run (a material changed)'

    def _to_full(self, values) -> np.ndarray:
        full = np.zeros(self.full.n_dofs)
        full[self._ids] = values
        return full

    # --- time stepping ---------------------------------------------------------
    def _held_signal_values(self, t, order) -> np.ndarray:
        """The held p (order 0), p_t (1) or p_tt (2) at time t on the held dofs."""
        if not self._held.size:
            return np.zeros(0)
        values = np.array([0.0 if signal is None else float(signal.evaluate(t)[order])
                           for signal in self._held_signals])
        return values[self._held_group]

    def _load(self, t) -> np.ndarray:
        """f(t) on the active dofs."""
        load = np.zeros(self._n_active)
        for item in self._loads:
            load[item.ids] += float(item.signal.evaluate(t)[item.order]) * item.values
        return load

    def _held_kinematics(self, t, initial) -> None:
        """Held p (and, initial, its exact rate and acceleration) at time t."""
        held = self._held
        if not held.size:
            return
        self._p[held] = self._held_signal_values(t, 0)
        if initial:
            self._v[held] = self._held_signal_values(t, 1)
            self._a[held] = self._held_signal_values(t, 2)

    def _initialize(self, t0) -> None:
        """The state at t0: p from the initial pressures (held dofs from their signals), v = 0 (held: ds/dt), a from
        the equation (Newmark: one M_ff solve; explicit: the lumped mass) and the energy tallies; probes record t0."""
        if not self._built or self._dirty:
            self._build()
        n = self._n_active
        self._adopt_host_state()
        self.time = float(t0)
        self._p = self._initial_nodal.copy()
        self._v = np.zeros(n)
        self._a = np.zeros(n)
        self._integral = np.zeros(n)
        self._held_kinematics(t0, initial=True)
        load = self._load(t0)
        free = self._free
        residual = load - self._stiffness @ self._p
        if self._damping is not None:
            residual -= self._damping @ self._v
        if self.scheme == 'newmark':
            if self._held.size:
                residual -= self._mass[:, self._held] @ self._a[self._held]
            if np.any(residual[free]):
                if self._mass_factor is None:
                    self._mass_factor = self.linear_solver.factorize_host(self._mass[free][:, free].tocsr(), real=True,
                                                                          symmetric=True)
                self._a[free] = self._mass_factor.solve_host(residual[free])
            self._p_prev = None
            self._reaction = self._held_reaction(self._p, self._v, self._a, load)
        else:
            dt = self.dt_limit()
            self._a[free] = residual[free] / self._lumped_mass[free]
            self._p_prev = self._p - dt * self._v + 0.5 * dt * dt * self._a
            if self._held.size:
                self._p_prev[self._held] = self._held_signal_values(t0 - dt, 0)
            self._explicit_dt = dt
            self._reaction = None
        self._load_now = load
        self._work_loads = self._work_reactions = self._dissipated = self._step_change = 0.0
        self._energy_start = self._energy()
        self._balance_broken = ''
        self._state_revision += 1
        self._velocity_cache = None
        if self._probe_rows is not None:
            self._probe_rows.restart()
        for probe, _, _ in self.probes:
            probe.clear()
        self._record_probes()

    def _held_reaction(self, p, v, a, load) -> np.ndarray:
        """Newmark reaction r_c = (M a + C v + K p - f)_c on the held rows."""
        if not self._held.size:
            return np.zeros(0)
        reaction = self._mass_held @ a + self._stiffness_held @ p - load[self._held]
        if self._damping_held is not None:
            reaction += self._damping_held @ v
        return reaction

    def _factor_newmark(self, dt) -> None:
        """Factorise A = c0 M_ff + c3 C_ff + K_ff for step dt, unless the kept factor is of that step (the previous one
        refreshed in place where the back end can), and keep A_fc for the held-value lift."""
        if self._factored_dt is not None and abs(dt - self._factored_dt) <= STEP_RTOL * self._factored_dt:
            return
        c0, _, _, c3, _, _ = newmark_constants(dt)
        system = c0 * self._mass + self._stiffness
        if self._damping is not None:
            system = system + c3 * self._damping
        system = system.tocsr()
        free, held = self._free, self._held
        self._factor = self.linear_solver.factorize_host(system[free][:, free].tocsr(), real=True, symmetric=True,
                                                         previous=self._factor)
        self._coupling = system[free][:, held].tocsr() if held.size else None
        self._factored_dt = dt

    def _newmark_step(self, t, dt) -> None:
        self._factor_newmark(dt)
        gamma = NEWMARK_GAMMA
        c0, c1, c2, c3, c4, c5 = newmark_constants(dt)
        p, v, a = self._p, self._v, self._a
        free, held = self._free, self._held
        t_new = t + dt
        load = self._load(t_new)
        rhs = load[free] + self._mass_free_rows @ (c0 * p + c1 * v + c2 * a)
        if self._damping_free_rows is not None:
            rhs += self._damping_free_rows @ (c3 * p + c4 * v + c5 * a)
        p_new = np.empty_like(p)
        if held.size:
            p_new[held] = self._held_signal_values(t_new, 0)
            rhs -= self._coupling @ p_new[held]
        p_new[free] = self._factor.solve_host(rhs)
        a_new = c0 * (p_new - p) - c1 * v - c2 * a
        v_new = v + dt * ((1.0 - gamma) * a + gamma * a_new)
        # energy tallies (module header): averaged loads, held-dof reactions and damping over the step
        v_bar = 0.5 * (v + v_new)
        self._work_loads += dt * float(v_bar @ (0.5 * (self._load_now + load)))
        reaction = self._held_reaction(p_new, v_new, a_new, load)
        if held.size:
            self._work_reactions += dt * float(v_bar[held] @ (0.5 * (self._reaction + reaction)))
        if self._damping is not None:
            self._dissipated += dt * float(v_bar @ (self._damping @ v_bar))
        self._integral += 0.5 * dt * (p + p_new)
        self._p, self._v, self._a = p_new, v_new, a_new
        self._load_now, self._reaction = load, reaction

    def _restart_leapfrog(self, dt) -> None:
        """Explicit: continue the host state with step dt (its rate kept, the energy jump booked as step_change);
        nothing when dt is the step it has."""
        if abs(dt - self._explicit_dt) <= STEP_RTOL * self._explicit_dt:
            return
        before = self._energy()
        self._p_prev = self._p - (dt / self._explicit_dt) * (self._p - self._p_prev)
        self._explicit_dt = dt
        self._step_change += self._energy() - before

    def _explicit_step(self, t, dt) -> None:
        self._restart_leapfrog(dt)
        p, p_prev = self._p, self._p_prev
        free, held = self._free, self._held
        load = self._load(t)
        stiffness_p = self._stiffness @ p
        mass_rate = self._lumped_mass / (dt * dt)
        damping_rate = self._lumped_damping / (2.0 * dt)
        p_new = np.empty_like(p)
        p_new[free] = ((load - stiffness_p + 2.0 * mass_rate * p - (mass_rate - damping_rate) * p_prev)[free]
                       / (mass_rate + damping_rate)[free])
        if held.size:
            p_new[held] = self._held_signal_values(t + dt, 0)
        w = 0.5 * (p_new - p_prev)
        self._work_loads += float(w @ load)
        if held.size:
            reaction = (mass_rate[held] * (p_new[held] - 2.0 * p[held] + p_prev[held])
                        + damping_rate[held] * (p_new[held] - p_prev[held]) + stiffness_p[held] - load[held])
            self._work_reactions += float(w[held] @ reaction)
        if self._damping is not None:
            self._dissipated += float((w * w) @ self._lumped_damping) / dt
        self._integral += 0.5 * dt * (p + p_new)
        self._p_prev, self._p = p, p_new
        self._load_now = load

    def _energy(self) -> float:
        """Newmark: 1/2 v.M v + 1/2 p.K p; explicit: 1/2 v+.M_L v+ + 1/2 p-.K p (v+ = (p - p-) / dt) [J; planar per
        metre of depth, axisymmetric per radian]."""
        if self.scheme == 'newmark':
            self._host_state('_p', '_v')
            return 0.5 * float(self._v @ (self._mass @ self._v)) + 0.5 * float(self._p @ (self._stiffness @ self._p))
        self._host_state('_p', '_p_prev')
        rate = (self._p - self._p_prev) / self._explicit_dt
        return (0.5 * float((rate * rate) @ self._lumped_mass)
                + 0.5 * float(self._p_prev @ (self._stiffness @ self._p)))

    # --- outputs ---------------------------------------------------------------
    def _record_probes(self) -> None:
        """One sample of every probe from the host p (device steps record their own rows)."""
        if not self.probes:
            return
        values = np.sum(self._p[self._probe_positions] * self._probe_weights, axis=1).astype(np.float32)
        if self._probe_rows is not None:
            self._probe_rows.append_host(self.time, values)
            return
        for (probe, _, _), value in zip(self.probes, values):
            probe.record_value(value, self.time)

    def _pressure_full(self) -> np.ndarray:
        self._host_state('_p')
        return self._to_full(self._p)

    def _publish(self) -> None:
        """The per-element centroid p of the current state into the state field (once per state)."""
        if self._published_revision == self._state_revision or not self._built:
            return
        basis = self._centroid_basis()
        centroid = np.where(self._active, self._pressure_full()[self.full.element_dofs] @ basis, 0.0)
        self.xp.copyto(self.fields['p'], self.xp.asarray(centroid, dtype=DTYPE))
        self._published_revision = self._state_revision

    def _element_velocity(self) -> np.ndarray:
        """(n_elements, dimensions) v = -(1 / rho) grad int p dt at the element centroids (0 off the fluid)."""
        if self._velocity_cache is None:
            self._host_state('_integral')
            gradients = self._centroid_gradients(self._to_full(self._integral))
            scale = np.where(self._active, -1.0 / np.where(self._active, self._rho, 1.0), 0.0)
            self._velocity_cache = gradients * scale[:, None]
        return self._velocity_cache

    def fem_field(self, component) -> tuple:
        """(Lagrange DofMap, host float64 coefficients) of a display component (the Session's triangle reads)."""
        if component in ('p', 'p_abs'):
            if not self._built:
                return self.full, np.zeros(self.full.n_dofs)
            values = self._pressure_full()
            return self.full, values if component == 'p' else np.abs(values)
        axes = 'xyz'[:self.dimensions]
        if component == 'v_abs' or (component.startswith('v_') and component[2:] in axes):
            if not self._built:
                return self.element_map, np.zeros(self.mesh.n_elements)
            velocity = self._element_velocity()
            if component == 'v_abs':
                return self.element_map, np.sqrt(np.sum(velocity * velocity, axis=1))
            return self.element_map, velocity[:, axes.index(component[2])]
        if component in self.material_schema:
            return self.element_map, _host(getattr(self.domain.materials, component))
        raise KeyError(f"{self._label()} has no field '{component}'")

    def _field_infos(self) -> dict:
        """The display FieldInfos of this instance (v_z in 3D only)."""
        return {name: info for name, info in FIELD_INFOS.items()
                if self.dimensions == 3 or name not in THREE_D_ONLY_FIELDS}

    def renderer(self):
        return FEMFieldRenderer(self, self.name, self._field_infos(), self._time_label)

    def _time_label(self) -> str:
        return f't = {self.time:.6g} s, step {self.n_steps}'

    def field_dofs(self, name):
        """fem DofMap of state field `name` (the transfer contract): per element (P0)."""
        if name not in self.state():
            raise ValueError(f"{self._label()} has no state field '{name}'")
        return self.element_map

    # --- hooks (solver_hooks) ----------------------------------------------------
    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to the initial state at t = 0 (a wave run restarts from its initial
        condition, not from the last field) with cleared probe series and energy tallies."""
        if self._dirty or not self._built:
            self._build()
        self._initialize(0.0)
        if self.structure_coupling is not None:   # the coupled state restarts too (rebuilt at the next step)
            self.structure_coupling.reset()

    def solution_state(self, materials=False) -> dict:
        """Host copies of the stepping state (p, v, a, previous p, pressure integral, time, energy tallies) and the
        centroid state field; materials: rho / sound_speed too."""
        self._publish()
        self._host_state()
        state = {'arrays': {name: None if getattr(self, name, None) is None else getattr(self, name).copy()
                            for name in STATE_VECTORS},
                 'scalars': {name: _copied(getattr(self, name)) for name in
                             ('time', 'n_steps', '_load_now', '_reaction', '_work_loads', '_work_reactions',
                              '_dissipated', '_step_change', '_energy_start', '_balance_broken', '_explicit_dt')
                             if hasattr(self, name)},
                 'fields': {name: host_copy(self.fields[name]) for name in STATE_NAMES}}
        if materials:
            state['materials'] = {name: host_copy(getattr(self.domain.materials, name)) for name in self.material_schema}
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back (arrays copied, state field and materials in place)."""
        self._adopt_host_state()
        for name, values in state['arrays'].items():
            setattr(self, name, None if values is None else values.copy())
        for name, value in state['scalars'].items():
            setattr(self, name, _copied(value))
        for name, values in state['fields'].items():
            write_host_into(self.fields[name], values)
        for name, values in state.get('materials', {}).items():
            write_host_into(getattr(self.domain.materials, name), values)
        self._state_revision += 1
        self._published_revision = self._state_revision   # the restored field is the published one
        self._velocity_cache = None

    def conservation_records(self):
        """ConservationSolver: acoustic_energy_balance since the initial state (module header): E - E0 = work of the
        loads + work of the held-dof reactions - damping losses (+ the energy jump of an explicit step change)."""
        if not self._built:
            return [{'check': 'acoustic_energy_balance', 'skipped': 'not built'}]
        if self._balance_broken:
            return [{'check': 'acoustic_energy_balance', 'skipped': self._balance_broken}]
        if not self.n_substeps:
            return [{'check': 'acoustic_energy_balance', 'skipped': 'no time step was taken'}]
        energy = self._energy()
        self._host_state('tallies')
        imbalance = (energy - self._energy_start) - (self._work_loads + self._work_reactions - self._dissipated
                                                     + self._step_change)
        gross = max(abs(energy), abs(self._energy_start), abs(self._work_loads), abs(self._work_reactions),
                    abs(self._dissipated))
        if not gross > 0.0:
            return [{'check': 'acoustic_energy_balance', 'skipped': 'no acoustic energy entered the model'}]
        unit = self._energy_unit()
        return [{'check': 'acoustic_energy_balance', 'residual': abs(imbalance) / gross,
                 'label': f'{self.scheme} steps', 'terms': {
                     'energy_start': self._energy_start, 'energy_now': energy, 'load_work': self._work_loads,
                     'held_reaction_work': self._work_reactions, 'damping_loss': self._dissipated,
                     'step_change': self._step_change, 'imbalance': imbalance, 'gross': gross},
                 'note': f'{unit}; the discrete energy of the scheme, exact up to round-off; residual = |imbalance| / '
                         'gross'}]
