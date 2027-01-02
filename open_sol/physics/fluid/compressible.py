"""Compressible ideal-gas flow (Euler, or Navier-Stokes with a viscosity) on the physical window of a 2D Domain or a
Domain3D by a finite-volume method: MUSCL reconstruction of the primitive variables (minmod limiter, first order next
to solids and where the reconstruction loses positivity), HLLC Riemann fluxes (one fused kernel twin per axis sweep),
central viscous and conductive face fluxes (conductivity from a Prandtl number), SSP-RK2 (Heun) time stepping at an
adaptive CFL step; float32 or float64 state on the Domain's array module (gpu and cpu backends). Gravity: a
well-balanced source (local isothermal hydrostatic reconstruction of density and pressure, Kaeppeli & Mishra 2014: a
discrete isothermal atmosphere at rest stays at rest to rounding) with hydrostatic ghosts at wall / slip faces.
Isothermal (optionally moving) walls: the conductive flux takes the wall temperature, the Riemann flux the adiabatic
mirror.

Mach range: shock-capturing at any Mach number; below Mach ~0.3 the lattice-Boltzmann physics (laminar_flow,
fluid_flow_3d) are the right tool (the acoustic CFL step and the HLLC dissipation, which grows as 1 / Mach relative to
the flow, make this solver slow and diffusive there; it has no low-Mach preconditioning)."""
import math

import numpy as np

from ...core.backend import array_module_of, cp, host_copy, to_host, write_host_into
from ...core.box_values import BoxValues
from ...core.constants import DTYPE, FACES, FACES_3D
from ...core.kernels import twin
from ...core.model_check import ERROR, model_check_of
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo, PhysicsRenderer
from ...core.solver_base import SUB_STEPS, PhysicsSolver

# MaterialGrid arrays: cells with heat_capacity_ratio > 1 and gas_constant > 0 are gas, the rest solid walls (slip,
# adiabatic; no-slip with a viscosity); 'viscosity' is shared with the lattice-Boltzmann physics (dynamic, Pa s)
GAS_SCHEMA = {'heat_capacity_ratio': 0.0, 'gas_constant': 0.0, 'viscosity': 0.0}
FACE_KINDS = ('wall', 'slip', 'inflow', 'outflow', 'pressure', 'periodic', 'isothermal')
_MIRROR_KINDS = ('wall', 'slip', 'isothermal')   # mirrored ghosts (hydrostatic along gravity)
OUTPUT_FIELDS = ('density', 'u_x', 'u_y', 'u_z', 'u_abs', 'pressure', 'temperature', 'mach')
GAUGE_FIELD = 'pressure_gauge'           # p - reference_pressure: exists only with a reference pressure
PROBE_QUANTITIES = {'density': 'kg/m^3', 'pressure': 'Pa', 'temperature': 'K', 'u_x': 'm/s', 'u_y': 'm/s',
                    'u_z': 'm/s', 'u_abs': 'm/s', 'mach': '1', GAUGE_FIELD: 'Pa'}
STATE_DTYPES = {'single': np.float32, 'double': np.float64}   # stepper precision -> dtype of the solver's own state
DEFAULT_CFL = 0.4
# SSP-RK2 + MUSCL-HLLC is stable up to a CFL number of ~1 per axis sum (CFL_LIMIT: no solver takes more); MAX_CFL keeps
# a margin for the per-step dt estimate: above it a run is refused (model_check)
MAX_CFL, CFL_LIMIT = 0.9, 1.0
CFL_CONSEQUENCE = (
    'the step has no margin for wave speeds that grow within it: shocks and expansions may oscillate or blow up (the '
    'run stops at a density or pressure <= 0 or NaN), and with a viscosity the viscous limit is loosened as much')
PERIODIC_GRAVITY_CONSEQUENCE = (
    'no hydrostatic pressure builds up along that axis: gravity acts as a uniform body force that accelerates the gas '
    'without end (up to the drag of the walls beside it), as in an endless channel')
SUBSTEP_SLACK = 0.05       # a runner step up to this fraction over the current CFL step is not split (the runner dt is
                           # the initial state's CFL step: any growth of the wave speed would double the steps);
                           # MAX_CFL (1 + SUBSTEP_SLACK) stays below 1
VISCOUS_DT_FACTOR = 0.5    # explicit diffusion: dt <= VISCOUS_DT_FACTOR / sum_a(2 nu_eff / dx_a^2) (x cfl / MAX_CFL)
_AXIS_NAMES = 'xyz'

# HLLC flux (Toro; Davis wave speeds) along the face normal: inputs the left / right primitive states (density, normal
# velocity, two tangential velocities, pressure) and the ratio of specific heats; outputs the fluxes of mass, normal
# momentum, the two tangential momenta and total energy E = p / (gamma - 1) + rho |u|^2 / 2. A mirrored state pair
# (wall) gives S* = 0: zero mass and energy flux, the pressure as the normal momentum flux. T = the dtype of the states:
# only the overloaded sqrt / fmin / fmax, since sqrtf / fminf / fmaxf round a double to float without a message (the
# literals 0.5f, 1.f are exact).
_HLLC_SOURCE = r'''
    const T g1 = gamma - 1.f;
    const T c_l = sqrt(gamma * p_l / rho_l);
    const T c_r = sqrt(gamma * p_r / rho_r);
    const T s_l = fmin(un_l - c_l, un_r - c_r);
    const T s_r = fmax(un_l + c_l, un_r + c_r);
    const T e_l = p_l / g1 + 0.5f * rho_l * (un_l * un_l + ut_l * ut_l + uw_l * uw_l);
    const T e_r = p_r / g1 + 0.5f * rho_r * (un_r * un_r + ut_r * ut_r + uw_r * uw_r);
    const T m_l = rho_l * (s_l - un_l);
    const T m_r = rho_r * (s_r - un_r);
    const T s_m = (p_r - p_l + un_l * m_l - un_r * m_r) / (m_l - m_r);
    const bool left = s_m >= 0.f;
    const T rho = left ? rho_l : rho_r, un = left ? un_l : un_r, ut = left ? ut_l : ut_r;
    const T uw = left ? uw_l : uw_r, p = left ? p_l : p_r, e = left ? e_l : e_r;
    const T m = left ? m_l : m_r, s = left ? s_l : s_r;
    T fr = rho * un, fn = rho * un * un + p, ft = rho * un * ut, fw = rho * un * uw, fe = un * (e + p);
    if (s_l < 0.f && s_r > 0.f) {
        // star state of the upwind side: U* = m / (s - s_m) (1, s_m, ut, uw, e / rho + (s_m - un)(s_m + p / m))
        const T factor = m / (s - s_m);
        fr += s * (factor - rho);
        fn += s * (factor * s_m - rho * un);
        ft += s * (factor * ut - rho * ut);
        fw += s * (factor * uw - rho * uw);
        fe += s * (factor * (e / rho + (s_m - un) * (s_m + p / m)) - e);
    }
    if (s_l >= 0.f) {
        fr = rho_l * un_l; fn = rho_l * un_l * un_l + p_l; ft = rho_l * un_l * ut_l; fw = rho_l * un_l * uw_l;
        fe = un_l * (e_l + p_l);
    } else if (s_r <= 0.f) {
        fr = rho_r * un_r; fn = rho_r * un_r * un_r + p_r; ft = rho_r * un_r * ut_r; fw = rho_r * un_r * uw_r;
        fe = un_r * (e_r + p_r);
    }
    f_rho = fr; f_mn = fn; f_mt = ft; f_mw = fw; f_e = fe;
'''
_hllc_gpu = cp.ElementwiseKernel(
    'T rho_l, T un_l, T ut_l, T uw_l, T p_l, T rho_r, T un_r, '
    'T ut_r, T uw_r, T p_r, T gamma',
    'T f_rho, T f_mn, T f_mt, T f_mw, T f_e',
    _HLLC_SOURCE, 'compressible_hllc_flux')


def _hllc_host(rho_l, un_l, ut_l, uw_l, p_l, rho_r, un_r, ut_r, uw_r, p_r, gamma):
    """numpy twin of the HLLC flux kernel (same arithmetic, in the dtype of rho_l)."""
    real = rho_l.dtype.type
    gamma = real(gamma)
    g1 = gamma - real(1.0)
    half = real(0.5)
    c_l = np.sqrt(gamma * p_l / rho_l)
    c_r = np.sqrt(gamma * p_r / rho_r)
    s_l = np.minimum(un_l - c_l, un_r - c_r)
    s_r = np.maximum(un_l + c_l, un_r + c_r)
    e_l = p_l / g1 + half * rho_l * (un_l * un_l + ut_l * ut_l + uw_l * uw_l)
    e_r = p_r / g1 + half * rho_r * (un_r * un_r + ut_r * ut_r + uw_r * uw_r)
    m_l = rho_l * (s_l - un_l)
    m_r = rho_r * (s_r - un_r)
    s_m = (p_r - p_l + un_l * m_l - un_r * m_r) / (m_l - m_r)
    left = s_m >= real(0.0)

    def pick(a, b):
        return np.where(left, a, b)
    rho, un, ut, uw, p, e = pick(rho_l, rho_r), pick(un_l, un_r), pick(ut_l, ut_r), pick(uw_l, uw_r), \
        pick(p_l, p_r), pick(e_l, e_r)
    m, s = pick(m_l, m_r), pick(s_l, s_r)
    fr, fn, ft, fw, fe = rho * un, rho * un * un + p, rho * un * ut, rho * un * uw, un * (e + p)
    star = (s_l < real(0.0)) & (s_r > real(0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        factor = m / (s - s_m)
        star_flux = (fr + s * (factor - rho), fn + s * (factor * s_m - rho * un), ft + s * (factor * ut - rho * ut),
                     fw + s * (factor * uw - rho * uw),
                     fe + s * (factor * (e / rho + (s_m - un) * (s_m + p / m)) - e))
    flux = [np.where(star, starred, plain) for starred, plain in zip(star_flux, (fr, fn, ft, fw, fe))]
    left_flux = (rho_l * un_l, rho_l * un_l * un_l + p_l, rho_l * un_l * ut_l, rho_l * un_l * uw_l,
                 un_l * (e_l + p_l))
    right_flux = (rho_r * un_r, rho_r * un_r * un_r + p_r, rho_r * un_r * ut_r, rho_r * un_r * uw_r,
                  un_r * (e_r + p_r))
    supersonic_left, supersonic_right = s_l >= real(0.0), s_r <= real(0.0)
    return tuple(np.where(supersonic_left, lf, np.where(supersonic_right, rf, value)).astype(rho_l.dtype, copy=False)
                 for lf, rf, value in zip(left_flux, right_flux, flux))


hllc_flux = twin('fluid.compressible_hllc_flux', _hllc_gpu, _hllc_host)


def _minmod(a, b, xp):
    """minmod(a, b): the smaller magnitude where a and b share a sign, else 0."""
    return xp.where(a * b > 0.0, xp.where(xp.abs(a) < xp.abs(b), a, b), a.dtype.type(0.0))


class GasFields:
    """Full-grid float32 SI fields (names: OUTPUT_FIELDS, with a reference pressure GAUGE_FIELD too) on array module xp,
    float32 also beside a float64 state; u_z stays 0 on a 2D domain."""

    def __init__(self, shape, xp, gauge=False):
        self.shape = tuple(shape)
        self.names = OUTPUT_FIELDS + ((GAUGE_FIELD,) if gauge else ())
        for name in self.names:
            setattr(self, name, xp.zeros(self.shape, dtype=DTYPE))


class GasRenderer(PhysicsRenderer):
    """Window-shaped float32 fields of a CompressibleFlow; parities of the slip mirror (velocity polar, scalars
    even)."""

    name = 'gas'
    field_infos = {
        'density': FieldInfo('density', 'Density', unit='kg/m^3', cmap='viridis', primary=True, parity='even'),
        'pressure': FieldInfo('pressure', 'Pressure', unit='Pa', cmap='viridis', parity='even'),
        'temperature': FieldInfo('temperature', 'Temperature', unit='K', cmap='inferno', parity='even',
                                 temperature=True),
        'mach': FieldInfo('mach', 'Mach number', unit='1', cmap='viridis', parity='even'),
        'u_abs': FieldInfo('u_abs', 'Flow speed |u|', unit='m/s', cmap='viridis', parity='even'),
        'u_x': FieldInfo('u_x', 'Velocity x', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_x'),
        'u_y': FieldInfo('u_y', 'Velocity y', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_y'),
        'u_z': FieldInfo('u_z', 'Velocity z', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_z'),
        GAUGE_FIELD: FieldInfo(GAUGE_FIELD, 'Pressure above the reference', unit='Pa', signed=True, cmap='RdBu_r',
                               parity='even'),
    }

    def __init__(self, physics):
        self.physics = physics
        if physics.reference_pressure is None:   # per instance: Session.available_fields reads it
            self.field_infos = {name: info for name, info in type(self).field_infos.items() if name != GAUGE_FIELD}

    def device_field(self, component: str):
        self.field_info(component)
        return getattr(self.physics.fields, component)[self.physics.window]

    def time_label(self):
        return f'finite-volume step {self.physics.total_steps}'


class CompressibleFlow(PhysicsSolver):
    """Compressible ideal gas on the physical window (uniform square / cubic cells) of a 2D or 3D Domain. Cells whose
    material has heat_capacity_ratio > 1 and gas_constant > 0 are gas (one gas: uniform gamma, R and viscosity), the
    rest solid walls; outer faces default to walls. viscosity > 0 adds the Navier-Stokes stresses (Stokes hypothesis)
    and heat conduction k = mu c_p / prandtl; 0 = Euler. Transient only (time-dependent study): the runner step is the
    CFL step of the initial state, each step sub-cycles at the current CFL step. gravity (g_x, g_y, g_z) [m/s^2]: the
    body force rho g in momentum and its work in energy, well-balanced for hydrostatic (isothermal) equilibria;
    periodic faces normal to a gravity component are refused (model_check), inflow / outflow / pressure faces normal to
    it hold no hydrostatic ghost (not balanced there). precision: 'single' or 'double' (STATE_DTYPES) of the state and
    all arithmetic; `fields` and probes are float32 in both. reference_pressure [Pa]: the field GAUGE_FIELD = p -
    reference_pressure, subtracted before the rounding to float32; None = no such field. model_gas {name of GAS_SCHEMA:
    value}: the values behind the float32 material arrays, which a double state takes in their place."""

    name = 'gas'
    type_label = 'compressible flow'
    long_step = SUB_STEPS   # step() splits dt at the current CFL step

    def __init__(self, domain, cfl: float = DEFAULT_CFL, prandtl: float = 0.71, gravity_x: float = 0.0,
                 gravity_y: float = 0.0, gravity_z: float = 0.0, precision: str = 'single', reference_pressure=None,
                 model_gas=None):
        if not 0.0 < cfl <= CFL_LIMIT:
            raise ValueError(f'cfl must lie in (0, {CFL_LIMIT:g}], got {cfl}')
        check = model_check_of(domain)
        if cfl > MAX_CFL and check.level == ERROR:   # overridden: the setting's soft range reports it at validation
            check.refuse(f'{self.type_label}: cfl = {cfl:g} should be <= {MAX_CFL:g}', CFL_CONSEQUENCE)
        if not prandtl > 0.0:
            raise ValueError(f'prandtl must be > 0, got {prandtl}')
        gravity = tuple(float(value) for value in (gravity_x, gravity_y, gravity_z))
        if not all(math.isfinite(value) for value in gravity):
            raise ValueError(f'gravity components must be finite, got {gravity}')
        if precision not in STATE_DTYPES:
            raise ValueError(f"precision must be one of {', '.join(STATE_DTYPES)}, got {precision!r}")
        if reference_pressure is not None and not math.isfinite(float(reference_pressure)):
            raise ValueError(f'reference_pressure must be finite, got {reference_pressure}')
        self.dtype = np.dtype(STATE_DTYPES[precision])
        self._real = self.dtype.type   # every scalar of the stepping code: a float32 one keeps float32 accuracy quietly
        self.reference_pressure = None if reference_pressure is None else float(reference_pressure)
        self._model_gas = dict(model_gas or {})
        self.cfl = float(cfl)
        self.prandtl = float(prandtl)
        self.gravity = gravity
        self.material_schema = dict(GAS_SCHEMA)
        self.probes = []
        self.runtime_warnings = []
        self.total_steps = 0
        self.n_runner_steps = 0
        self.max_substeps = 0
        self.fields = None
        self._initial = None          # window (rho, u_x, u_y, u_z, p) of set_initial_state until finalize
        self._initial_set = None      # window bool: cells an initial state covers
        self._next_dt = None
        self._runner_dt = None
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the gas arrays, check the window has uniform square / cubic cells, allocate state and fields."""
        self.domain = domain
        self.xp = xp = domain.xp
        self.ndim = int(getattr(domain, 'dimensions', 2))
        if self.ndim not in (2, 3):
            raise ValueError(f"{self.type_label} '{self.name}' needs a 2D or 3D domain, got {self.ndim}D")
        domain.materials.add_properties(self.material_schema)
        grid_shape = tuple(int(count) for count in domain.materials.shape)
        self.window = tuple(slice(*axis_window.indices(count)[:2]) for axis_window, count in
                            zip(domain.physical_window(), grid_shape))
        self.window_shape = tuple(axis_window.stop - axis_window.start for axis_window in self.window)
        widths = np.concatenate([np.asarray(axis_widths)[axis_window]
                                 for axis_widths, axis_window in zip(domain.cell_widths(), self.window)])
        if not np.allclose(widths, widths[0], rtol=1e-6, atol=0.0):
            raise ValueError(f"{self.type_label} '{self.name}' needs a uniform mesh with square / cubic cells on the "
                             f'physical window (cell widths from {widths.min():.4g} to {widths.max():.4g} m): set the '
                             'mesh mode to uniform')
        self.dx = float(widths[0])
        if self.ndim == 2 and self.gravity[2] != 0.0:
            raise ValueError(f"{self.type_label} '{self.name}': a 2D model has no z axis (gravity_z = "
                             f'{self.gravity[2]:g} must be 0)')
        self.faces_names = FACES_3D if self.ndim == 3 else FACES
        if not hasattr(self, 'faces'):
            self.faces = {face: ('wall', None) for face in self.faces_names}
        if self.fields is None or self.fields.shape != grid_shape or array_module_of(self.fields.density) is not xp:
            self.fields = GasFields(grid_shape, xp, gauge=self.reference_pressure is not None)
        n_vars = self.ndim + 2
        self.n_vars = n_vars
        self._state = xp.zeros((n_vars,) + self.window_shape, dtype=self.dtype)       # rho, rho u_a, E
        self._stage = xp.zeros_like(self._state)
        self._update = xp.zeros_like(self._state)
        self._padded = xp.zeros((n_vars,) + tuple(count + 4 for count in self.window_shape), dtype=self.dtype)
        self._gas = xp.zeros(self.window_shape, dtype=np.bool_)
        self._gas_padded = xp.ones(tuple(count + 4 for count in self.window_shape), dtype=np.bool_)
        self._gamma = self._gas_constant = self._viscosity = None
        self._trivial_axes = (False,) * self.ndim
        self._next_dt = self._runner_dt = None

    def finalize(self) -> None:
        """Read the gas, apply the initial state and take the CFL step of it (once; later calls refresh nothing)."""
        if self._runner_dt is not None:
            return
        self._refresh_gas()
        self._start_from_initial_state()
        self._next_dt = self._stable_dt()
        self._runner_dt = self._next_dt

    def materials_changed(self, names) -> None:
        if not set(GAS_SCHEMA) & set(names):
            return
        if self.total_steps:
            raise ValueError(f"{self.type_label} '{self.name}': the gas materials ({', '.join(sorted(GAS_SCHEMA))}) "
                             'cannot change during a run (one gas, read at the start)')
        if self._runner_dt is not None:   # rewritten after finalize, before the first step: read them again
            self._refresh_gas()
            self._next_dt = self._runner_dt = self._stable_dt()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Advance dt in equal SSP-RK2 steps of at most (1 + SUBSTEP_SLACK) x the current CFL step, publish, record
        probes."""
        if dt is None or not math.isfinite(dt):
            raise ValueError(f"{self.type_label} '{self.name}' steps in time only: run it in a time-dependent study")
        if self._next_dt is None:
            self.finalize()
        t = 0.0 if t is None else float(t)
        n_steps = max(1, math.ceil(dt / (self._next_dt * (1.0 + SUBSTEP_SLACK))))
        h = dt / n_steps
        for _ in range(n_steps):
            self._rk2(h)
        self.total_steps += n_steps
        self.n_runner_steps += 1
        self.max_substeps = max(self.max_substeps, n_steps)
        self._next_dt = self._stable_dt()   # health check of the new state (raises on NaN / negative rho or p)
        self._publish()
        self._record_probes(t + dt)

    def dt_limit(self) -> float:
        """The CFL step of the initial state (the runner's fixed step; each step sub-cycles to the current CFL)."""
        if self._runner_dt is None:
            self.finalize()
        return self._runner_dt

    def state(self) -> dict:
        return {name: getattr(self.fields, name) for name in OUTPUT_FIELDS}

    def renderer(self):
        return GasRenderer(self)

    def work_counters(self) -> dict:
        return {'fv_steps': self.total_steps, 'runner_steps': self.n_runner_steps}

    def solve_summary(self) -> str:
        n_gas = 0 if self._gas is None else int(self._gas.sum())
        model = 'Euler' if not self._viscosity else f'Navier-Stokes (mu {self._viscosity:.4g} Pa s)'
        if any(self.gravity[:self.ndim]):
            model += f', gravity {self.gravity[:self.ndim]} m/s^2 (well-balanced)'
        isothermal = [face for face, (kind, _) in self.faces.items() if kind == 'isothermal']
        if isothermal:
            model += f", isothermal walls on {', '.join(isothermal)}"
        return (f'finite volume MUSCL-HLLC + SSP-RK2, {model}, {n_gas} gas cells, {self.total_steps} steps in '
                f'{self.n_runner_steps} runner steps (at most {self.max_substeps} per runner step), cfl {self.cfl:g}')

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ------------------
    def solution_state(self, materials=False) -> dict:
        return {'state': host_copy(self._state), 'fields': {name: host_copy(getattr(self.fields, name))
                                                           for name in self.fields.names},
                'total_steps': self.total_steps}

    def restore_solution(self, state) -> None:
        write_host_into(self._state, state['state'])
        for name, values in state['fields'].items():
            write_host_into(getattr(self.fields, name), values)
        self.total_steps = state['total_steps']
        self._next_dt = self._stable_dt()

    # --- gas API (features, scripts) ---------------------------------------------

    def set_wall(self, face: str) -> None:
        """No-slip adiabatic wall (slip when the gas has no viscosity)."""
        self._set_face(face, 'wall', None)

    def set_isothermal_wall(self, face: str, temperature, velocity=(0.0, 0.0, 0.0)) -> None:
        """No-slip wall at a fixed temperature [K] moving along itself at velocity (u_x, u_y, u_z) [m/s] (the normal
        component 0; uniform values): the conductive flux through the face takes the wall temperature, the stress the
        wall velocity; the Riemann (inviscid) flux sees the adiabatic mirror (no mass through the face). Needs a gas
        viscosity (validated at the start)."""
        temperature = float(temperature)
        velocity = tuple(float(value) for value in velocity)
        if not temperature > 0.0:
            raise ValueError(f'isothermal wall on {face} needs a temperature > 0 K, got {temperature}')
        if len(velocity) != 3 or not all(math.isfinite(value) for value in velocity):
            raise ValueError(f'isothermal wall on {face} needs three finite velocity components, got {velocity}')
        if face in self.faces_names and velocity['xyz'.index(face[0])] != 0.0:
            raise ValueError(f'isothermal wall on {face} moves along itself only: the normal velocity must be 0, got '
                             f"{velocity['xyz'.index(face[0])]}")
        if self.ndim == 2 and velocity[2] != 0.0:
            raise ValueError(f'isothermal wall on {face}: a 2D model has no u_z (got {velocity[2]})')
        self._set_face(face, 'isothermal', (temperature,) + velocity)

    def set_slip(self, face: str) -> None:
        """Slip (symmetry) wall: mirrored normal velocity, adiabatic."""
        self._set_face(face, 'slip', None)

    def set_inflow(self, face: str, density, u_x, u_y, u_z, pressure) -> None:
        """Fixed ghost state (density [kg/m^3], velocity [m/s], pressure [Pa]): exact for supersonic inflow; a subsonic
        inflow over-specifies (the HLLC flux takes what the characteristics carry in)."""
        values = tuple(float(value) for value in (density, u_x, u_y, u_z, pressure))
        if not (values[0] > 0.0 and values[4] > 0.0):
            raise ValueError(f'inflow on {face} needs density > 0 and pressure > 0, got {values[0]}, {values[4]}')
        if self.ndim == 2 and values[3] != 0.0:
            raise ValueError(f'inflow on {face}: a 2D model has no u_z (got {values[3]})')
        self._set_face(face, 'inflow', values)

    def set_outflow(self, face: str) -> None:
        """Transmissive (zero-gradient) face: exact for supersonic outflow, weakly reflecting otherwise."""
        self._set_face(face, 'outflow', None)

    def set_pressure_outlet(self, face: str, pressure) -> None:
        """Subsonic outlet: ghost pressure fixed, density and velocity extrapolated."""
        pressure = float(pressure)
        if not pressure > 0.0:
            raise ValueError(f'pressure outlet on {face} needs pressure > 0, got {pressure}')
        self._set_face(face, 'pressure', (pressure,))

    def set_periodic(self, axis: str) -> None:
        if axis not in _AXIS_NAMES[:self.ndim]:
            raise ValueError(f'axis must be one of {tuple(_AXIS_NAMES[:self.ndim])}, got {axis!r}')
        for side in ('lo', 'hi'):
            self._set_face(f'{axis}_{side}', 'periodic', None)

    def set_initial_state(self, mask, density, u_x=0.0, u_y=0.0, u_z=0.0, pressure=0.0) -> None:
        """Initial density [kg/m^3], velocity [m/s] and pressure [Pa] (scalars, arrays or BoxValues) on the window
        cells under the full-grid mask (later calls win their cells), applied at finalize; every gas cell needs one."""
        xp = self.xp
        if self.ndim == 2 and not (np.ndim(u_z) == 0 and not isinstance(u_z, BoxValues) and float(u_z) == 0.0):
            raise ValueError('a 2D model has no u_z: the initial u_z must be 0')
        mask_window = self._window_mask(mask)
        if self._initial is None:
            self._initial = tuple(xp.zeros(self.window_shape, dtype=self.dtype) for _ in range(5))
            self._initial_set = xp.zeros(self.window_shape, dtype=np.bool_)
        for target, value in zip(self._initial, (density, u_x, u_y, u_z, pressure)):
            if isinstance(value, BoxValues):
                value.copy_masked_to(target, mask_window, self.window)
            else:
                xp.copyto(target, xp.asarray(self._window_values(value), dtype=self.dtype), where=mask_window)
        self._initial_set |= mask_window

    def add_probe(self, *cell, component: str = 'density') -> FieldProbe:
        """Record `component` (PROBE_QUANTITIES) at full-grid window cell (ix, iy[, iz]) after every step."""
        if component not in PROBE_QUANTITIES:
            raise ValueError(f"probe component must be one of {list(PROBE_QUANTITIES)}, got {component!r}")
        if component == GAUGE_FIELD and self.reference_pressure is None:
            raise ValueError(f"{self.type_label} '{self.name}': a probe of {GAUGE_FIELD} needs a reference_pressure")
        if len(cell) != self.ndim or not all(axis_window.start <= index < axis_window.stop
                                             for axis_window, index in zip(self.window, cell)):
            raise ValueError(f'gas probe cell {cell} lies outside the physical window')
        probe = FieldProbe(cell[0], cell[1], component, iz=cell[2] if self.ndim == 3 else None)
        self.probes.append(probe)
        return probe

    @property
    def gas_mask(self):
        return self._gas

    # --- internals ------------------------------------------------------------

    def _set_face(self, face, kind, values):
        if face not in self.faces_names:
            raise ValueError(f'unknown face {face!r}; expected one of {self.faces_names}')
        self.faces[face] = (kind, values)

    def _window_mask(self, mask):
        mask = self.xp.asarray(mask)
        if mask.shape != self.fields.shape:
            raise ValueError(f'initial state mask must be a full-grid {self.fields.shape} array, got {mask.shape}')
        return mask[self.window]

    def _window_values(self, value):
        """A host scalar, or the window part of a full-grid (3D: also (nx, ny, 1)) array / BoxValues."""
        if isinstance(value, BoxValues):
            return value.window_array(self.window, dtype=self.dtype)
        if np.ndim(value) == 0:
            return float(value) if array_module_of(value) is np else value
        array = self.xp.asarray(value, dtype=self.dtype)
        if array.shape == self.fields.shape:
            return array[self.window]
        if self.ndim == 3 and array.shape == self.fields.shape[:2] + (1,):
            return array[self.window[0], self.window[1], :]
        raise ValueError(f'values must be a scalar, a full-grid {self.fields.shape} array or BoxValues, got shape '
                         f'{array.shape}')

    def _refresh_gas(self):
        """Gas mask and the one gas's gamma, R and viscosity (host scalars); raises for no gas or several gases."""
        xp = self.xp
        materials = self.domain.materials
        gamma = materials.heat_capacity_ratio[self.window]
        gas_constant = materials.gas_constant[self.window]
        viscosity = materials.viscosity[self.window]
        gas = (gamma > 1.0) & (gas_constant > 0.0)
        big, small = DTYPE(np.inf), DTYPE(-np.inf)
        values = [float(value) for value in to_host(xp.stack([
            gas.sum().astype(DTYPE),
            xp.where(gas, gamma, big).min(), xp.where(gas, gamma, small).max(),
            xp.where(gas, gas_constant, big).min(), xp.where(gas, gas_constant, small).max(),
            xp.where(gas, viscosity, big).min(), xp.where(gas, viscosity, small).max()]))]
        if values[0] == 0.0:
            raise ValueError(f"{self.type_label} '{self.name}': no window cell is gas; assign a material with "
                             'heat_capacity_ratio > 1 and gas_constant > 0 to the flow region')
        if values[1] != values[2] or values[3] != values[4] or values[5] != values[6]:
            raise ValueError(f"{self.type_label} '{self.name}' takes one gas: heat_capacity_ratio {values[1]:.6g} .. "
                             f'{values[2]:.6g}, gas_constant {values[3]:.6g} .. {values[4]:.6g}, viscosity '
                             f'{values[5]:.6g} .. {values[6]:.6g} over the gas cells')
        if values[5] < 0.0:
            raise ValueError(f"{self.type_label} '{self.name}': viscosity must be >= 0, got {values[5]}")
        self._gamma, self._gas_constant, self._viscosity = (
            self._model_value(name, value) for name, value in zip(GAS_SCHEMA, (values[1], values[3], values[5])))
        xp.copyto(self._gas, gas)
        interior = tuple(slice(2, count + 2) for count in self.window_shape)
        self._gas_padded.fill(True)
        self._gas_padded[interior] = gas
        for axis in range(self.ndim):
            lo, hi = self._axis_faces(axis)
            if (self.faces[lo][0] == 'periodic') != (self.faces[hi][0] == 'periodic'):
                raise ValueError(f"{self.type_label} '{self.name}': periodic {_AXIS_NAMES[axis]} needs both {lo} and "
                                 f'{hi} periodic, got {self.faces[lo][0]} / {self.faces[hi][0]}')
            if self.faces[lo][0] == 'periodic' and self.gravity[axis] != 0.0:
                model_check_of(self.domain).refuse(
                    f"{self.type_label} '{self.name}': periodic {_AXIS_NAMES[axis]} with gravity_{_AXIS_NAMES[axis]} = "
                    f'{self.gravity[axis]:g} m/s^2: the hydrostatic pressure is not periodic (close those faces with '
                    'walls)', PERIODIC_GRAVITY_CONSEQUENCE)
            if self.faces[lo][0] == 'periodic':
                # beyond a periodic face lie the cells of the other side, solid ones included; the ghosts of every other
                # face are gas (a mirror or a state of the gas cell beside them)
                count = self.window_shape[axis]
                before = (slice(None),) * axis
                for ghost in (0, 1, count + 2, count + 3):
                    self._gas_padded[before + (ghost,)] = self._gas_padded[before + (2 + (ghost - 2) % count,)]
        # a one-cell periodic axis: both faces see the same state pair, so its sweep adds exactly 0 (skipped)
        self._trivial_axes = tuple(self.window_shape[axis] == 1 and self.faces[self._axis_faces(axis)[0]][0] ==
                                   'periodic' for axis in range(self.ndim))
        isothermal = [face for face, (kind, _) in self.faces.items() if kind == 'isothermal']
        if isothermal and not self._viscosity:
            raise ValueError(f"{self.type_label} '{self.name}': isothermal walls ({', '.join(isothermal)}) need a gas "
                             'viscosity (heat conduction k = mu c_p / prandtl); without one the gas conducts no heat')

    def _model_value(self, name, value):
        """The value of a gas property the solver runs on: that of its float32 material array (the same in every gas
        cell), for a double state the model's own, if the array holds that one rounded."""
        model_value = self._model_gas.get(name)
        if self.dtype == DTYPE or model_value is None or float(DTYPE(model_value)) != value:
            return value
        return float(model_value)

    def _axis_faces(self, axis):
        name = _AXIS_NAMES[axis]
        return f'{name}_lo', f'{name}_hi'

    def _start_from_initial_state(self):
        """Conserved state of the initial (rho, u, p) on the gas cells; solid cells hold a quiet reference state (rho
        1, u 0, p 1: finite primitives, never used). Raises when a gas cell has no initial state or rho / p <= 0."""
        xp = self.xp
        gas = self._gas
        if self._initial is None:
            raise ValueError(f"{self.type_label} '{self.name}' needs an initial state (density and pressure > 0) on "
                             'every gas cell (initial_state feature / set_initial_state)')
        density, u_x, u_y, u_z, pressure = self._initial
        uncovered, bad = (int(value) for value in to_host(xp.stack([
            (gas & ~self._initial_set).sum(), (gas & ~((density > 0.0) & (pressure > 0.0))).sum()])))
        if uncovered or bad:
            raise ValueError(f"{self.type_label} '{self.name}': {uncovered} gas cells have no initial state and "
                             f'{bad} have density or pressure <= 0 (every gas cell needs density > 0 and pressure > 0)')
        velocity = (u_x, u_y, u_z)[:self.ndim]
        one = self._real(1.0)
        rho = xp.where(gas, density, one)
        self._state[0] = rho
        kinetic = xp.zeros(self.window_shape, dtype=self.dtype)
        for axis, component in enumerate(velocity):
            moving = xp.where(gas, component, self._real(0.0))
            self._state[1 + axis] = rho * moving
            kinetic += moving * moving
        self._state[-1] = xp.where(gas, pressure, one) / self._real(self._gamma - 1.0) + self._real(0.5) * rho * kinetic
        self._initial = self._initial_set = None
        self._publish()

    def _primitive(self, state, out):
        """Primitive (rho, u_a, p) of a conserved state into out (same shape)."""
        rho = state[0]
        out[0] = rho
        kinetic = None
        for axis in range(self.ndim):
            out[1 + axis] = state[1 + axis] / rho
            term = state[1 + axis] * out[1 + axis]
            kinetic = term if kinetic is None else kinetic + term
        out[-1] = self._real(self._gamma - 1.0) * (state[-1] - self._real(0.5) * kinetic)
        return out

    def _layer(self, axis, index, component=None):
        """Index of padded layer `index` along axis (all components, or one), full extent on the other axes."""
        head = (slice(None),) if component is None else (component,)
        return head + (slice(None),) * axis + (index,)

    def _fill_ghosts(self, padded):
        """Two ghost layers per side (nearest layer on both sides first: a one-cell axis mirrors through the other
        side's ghost), axis by axis over the full extent of the other axes (later axes fill the corners)."""
        for axis in range(self.ndim):
            count = self.window_shape[axis]
            lo, hi = self._axis_faces(axis)
            for layer in (0, 1):
                for side, face in ((0, lo), (1, hi)):
                    kind, values = self.faces[face]
                    ghost = (1 - layer) if side == 0 else count + 2 + layer
                    if kind == 'periodic':
                        source = (count + 1 - layer) if side == 0 else 2 + layer
                    elif kind in _MIRROR_KINDS:
                        source = (2 + layer) if side == 0 else count + 1 - layer
                    else:
                        source = 2 if side == 0 else count + 1
                    target = self._layer(axis, ghost)
                    if kind == 'inflow':
                        density, *velocity, pressure = values
                        padded[self._layer(axis, ghost, 0)] = density
                        for component in range(self.ndim):
                            padded[self._layer(axis, ghost, 1 + component)] = velocity[component]
                        padded[self._layer(axis, ghost, self.n_vars - 1)] = pressure
                        continue
                    padded[target] = padded[self._layer(axis, source)]
                    gravity = self.gravity[axis]
                    if gravity and kind in _MIRROR_KINDS:
                        # hydrostatic ghost: the mirrored density and pressure carried along the source cell's local
                        # isothermal equilibrium over the ghost-source distance (-(1 + 2 layer) dx on lo, + on hi)
                        distance = (1 + 2 * layer) * self.dx * (1.0 if side else -1.0)
                        factor = self.xp.exp(padded[self._layer(axis, ghost, 0)] * self._real(gravity * distance)
                                             / padded[self._layer(axis, ghost, self.n_vars - 1)])
                        padded[self._layer(axis, ghost, 0)] *= factor
                        padded[self._layer(axis, ghost, self.n_vars - 1)] *= factor
                    if kind in ('wall', 'isothermal'):
                        flipped = range(self.ndim) if self._viscosity else (axis,)
                    elif kind == 'slip':
                        flipped = (axis,)
                    else:
                        flipped = ()
                    for component in flipped:
                        padded[self._layer(axis, ghost, 1 + component)] *= self._real(-1.0)
                    if kind == 'isothermal':
                        # a moving no-slip wall: the ghost's tangential velocity 2 U_wall - u
                        for component in range(self.ndim):
                            if component != axis and values[1 + component]:
                                padded[self._layer(axis, ghost, 1 + component)] += self._real(
                                    2.0 * values[1 + component])
                    if kind == 'pressure':
                        padded[self._layer(axis, ghost, self.n_vars - 1)] = values[0]

    def _residual(self, state, out):
        """out = d state / dt of the finite-volume operator (0 on solid cells)."""
        padded = self._padded
        interior = tuple(slice(2, count + 2) for count in self.window_shape)
        self._primitive(state, padded[(slice(None),) + interior])
        self._fill_ghosts(padded)
        out.fill(0.0)
        for axis in range(self.ndim):
            if self._trivial_axes[axis]:
                continue
            self._axis_update(padded, axis, out)
        if any(self.gravity[:self.ndim]):
            self._add_gravity(padded[(slice(None),) + interior], out)
        out *= self._gas

    def _add_gravity(self, primitive, out):
        """Well-balanced gravity source of the primitive window state: momentum S_a = (p0(x + dx/2) - p0(x - dx/2)) /
        dx = 2 p sinh(b_a) / dx along each gravity axis (p0 the cell's local isothermal equilibrium, b_a = g_a dx rho /
        (2 p) = g_a dx / (2 R T); -> rho g_a), energy u . S (the work of the same force)."""
        xp = self.xp
        rho, pressure = primitive[0], primitive[-1]
        work = None
        for axis in range(self.ndim):
            gravity = self.gravity[axis]
            if not gravity:
                continue
            source = (self._real(2.0 / self.dx) * pressure
                      * xp.sinh(self._real(0.5 * gravity * self.dx) * rho / pressure))
            out[1 + axis] += source
            term = primitive[1 + axis] * source
            work = term if work is None else work + term
        out[-1] += work

    def _axis_update(self, padded, axis, out):
        """Add -(F_{i+1/2} - F_{i-1/2}) / dx of the faces normal to axis to out."""
        xp = self.xp
        count = self.window_shape[axis]
        others = [other for other in range(self.ndim) if other != axis]
        # moved views: the axis next to the components; transverse interior (cells) or full padded (gradients)
        full = xp.moveaxis(padded, axis + 1, 1)
        gas_full = xp.moveaxis(self._gas_padded, axis, 0)
        transverse = (slice(2, -2),) * len(others)
        cells = full[(slice(None), slice(None)) + transverse]          # (n_vars, count + 4, interior...)
        gas = gas_full[(slice(None),) + transverse]                     # (count + 4, interior...)
        minus = cells[:, 1:-1] - cells[:, :-2]                         # padded cells 1 .. count + 2
        plus = cells[:, 2:] - cells[:, 1:-1]
        slope = _minmod(minus, plus, xp)
        del minus, plus
        centre_l, centre_r = cells[:, 1:count + 2], cells[:, 2:count + 3]   # faces between padded k, k + 1
        gravity = self.gravity[axis]
        if gravity:
            # well-balanced: density and pressure reconstructed as deviations from each cell's local isothermal
            # equilibrium q0(x) = q exp(g (x - x_k) / (R T_k)) (b = g dx / (2 R T) = g dx rho / (2 p)), whose face
            # values are the first-order states: a discrete isothermal atmosphere has equal face states
            grow = xp.exp(cells[0] * self._real(0.5 * gravity * self.dx) / cells[-1])   # q0(x_k + dx/2) / q_k
            inner_grow = grow[1:-1]
            for component in (0, self.n_vars - 1):
                values = cells[component]
                centre = values[1:-1]
                slope[component] = _minmod(centre / (inner_grow * inner_grow) - values[:-2],
                                           values[2:] - centre * inner_grow * inner_grow, xp)
            base_l, base_r = centre_l.copy(), centre_r.copy()
            for component in (0, self.n_vars - 1):
                base_l[component] *= grow[1:count + 2]
                base_r[component] /= grow[2:count + 3]
            del grow, inner_grow
        else:
            base_l, base_r = centre_l, centre_r
        slope *= (gas[1:-1] & gas[:-2] & gas[2:])                      # first order next to solids
        half = self._real(0.5)
        left = base_l + half * slope[:, 0:count + 1]
        right = base_r - half * slope[:, 1:count + 2]
        del slope
        normal = 1 + axis
        positive = ((left[0] > 0.0) & (left[-1] > 0.0) & (right[0] > 0.0) & (right[-1] > 0.0))
        left = xp.where(positive, left, base_l)
        right = xp.where(positive, right, base_r)
        solid_l, solid_r = ~gas[1:count + 2], ~gas[2:count + 3]
        # a face with one solid side: the gas cell's (first-order, with gravity hydrostatic) face state against its
        # mirror (zero normal velocity at the face)
        mirror_r = base_l.copy()
        mirror_r[normal] *= self._real(-1.0)
        mirror_l = base_r.copy()
        mirror_l[normal] *= self._real(-1.0)
        left = xp.where(solid_r & ~solid_l, base_l, xp.where(solid_l & ~solid_r, mirror_l, left))
        right = xp.where(solid_r & ~solid_l, mirror_r, xp.where(solid_l & ~solid_r, base_r, right))
        del base_l, base_r
        del mirror_l, mirror_r
        tangential = [1 + other for other in others]
        zero = self._real(0.0)
        flux = hllc_flux(left[0], left[normal], left[tangential[0]], left[tangential[1]] if len(others) > 1 else zero,
                         left[-1], right[0], right[normal], right[tangential[0]],
                         right[tangential[1]] if len(others) > 1 else zero, right[-1], self._real(self._gamma))
        components = [None] * self.n_vars
        components[0], components[normal], components[-1] = flux[0], flux[1], flux[4]
        for index, component in enumerate(tangential):
            components[component] = flux[2 + index]
        if self._viscosity:
            self._subtract_viscous(full, gas_full, axis, others, count, components)
        scale = self._real(1.0 / self.dx)
        moved_out = xp.moveaxis(out, axis + 1, 1)
        for component, face_flux in enumerate(components):
            moved_out[component] -= (face_flux[1:] - face_flux[:-1]) * scale

    def _subtract_viscous(self, full, gas_full, axis, others, count, components):
        """Navier-Stokes stress and conduction through the faces normal to axis: F -= (0, tau_a., u . tau_a + k dT/dx_a);
        normal derivatives by the two cells (a solid side: its no-slip adiabatic mirror), tangential ones by the mean
        of the two cells' central differences (0 at a face with a solid side)."""
        xp = self.xp
        mu = self._real(self._viscosity)
        conductivity = self._real(self._viscosity * self._gamma * self._gas_constant
                                  / ((self._gamma - 1.0) * self.prandtl))
        inverse_r = self._real(1.0 / self._gas_constant)
        inv_dx = self._real(1.0 / self.dx)
        half = self._real(0.5)
        transverse = (slice(2, -2),) * len(others)
        ndim = self.ndim
        cells = full[(slice(None), slice(None)) + transverse]
        gas = gas_full[(slice(None),) + transverse]
        solid_l, solid_r = ~gas[1:count + 2], ~gas[2:count + 3]
        wall_face = solid_l | solid_r
        velocity_l = [cells[1 + c, 1:count + 2] for c in range(ndim)]
        velocity_r = [cells[1 + c, 2:count + 3] for c in range(ndim)]
        temperature_l = cells[-1, 1:count + 2] / cells[0, 1:count + 2] * inverse_r
        temperature_r = cells[-1, 2:count + 3] / cells[0, 2:count + 3] * inverse_r
        # no-slip adiabatic mirror of the gas side for a solid neighbour
        velocity_l = [xp.where(solid_l, -right, left) for left, right in zip(velocity_l, velocity_r)]
        velocity_r = [xp.where(solid_r, -left, right) for left, right in zip(velocity_l, velocity_r)]
        temperature_l = xp.where(solid_l, temperature_r, temperature_l)
        temperature_r = xp.where(solid_r, temperature_l, temperature_r)
        # isothermal outer walls: the ghost temperature 2 T_wall - T of the gas cell (conduction to the wall over
        # dx / 2; the ghost state itself is the adiabatic mirror of the Riemann flux)
        lo, hi = self._axis_faces(axis)
        if self.faces[lo][0] == 'isothermal':
            temperature_l[0] = self._real(2.0 * self.faces[lo][1][0]) - temperature_r[0]
        if self.faces[hi][0] == 'isothermal':
            temperature_r[count] = self._real(2.0 * self.faces[hi][1][0]) - temperature_l[count]
        gradient = [[None] * ndim for _ in range(ndim)]   # gradient[i][j] = d u_j / d x_i at the faces
        for c in range(ndim):
            gradient[axis][c] = (velocity_r[c] - velocity_l[c]) * inv_dx
        for position, other in enumerate(others):
            moved_axis = 2 + position   # the other axis in the moved (component, axis, others...) array
            upper_index = [slice(None), slice(None)] + [slice(2, -2)] * len(others)
            lower_index = list(upper_index)
            size = full.shape[moved_axis]
            upper_index[moved_axis] = slice(3, size - 1)    # the transverse interior shifted by +1 / -1 cell
            lower_index[moved_axis] = slice(1, size - 3)
            upper, lower = full[tuple(upper_index)], full[tuple(lower_index)]
            for c in range(ndim):
                central = (upper[1 + c] - lower[1 + c]) * (half * inv_dx)   # every padded cell along axis
                face = half * (central[1:count + 2] + central[2:count + 3])
                gradient[other][c] = xp.where(wall_face, self._real(0.0), face)
        divergence = gradient[0][0]
        for c in range(1, ndim):
            divergence = divergence + gradient[c][c]
        two_thirds = self._real(2.0 / 3.0)
        energy = conductivity * (temperature_r - temperature_l) * inv_dx
        for c in range(ndim):
            stress = mu * (gradient[axis][c] + gradient[c][axis])
            if c == axis:
                stress = stress - two_thirds * mu * divergence
            components[1 + c] = components[1 + c] - stress
            energy = energy + half * (velocity_l[c] + velocity_r[c]) * stress
        components[-1] = components[-1] - energy

    def _rk2(self, h):
        """One SSP-RK2 (Heun) step of size h: U1 = U + h L(U); U = (U + U1 + h L(U1)) / 2."""
        state, stage, update = self._state, self._stage, self._update
        self._residual(state, update)
        self.xp.multiply(update, self._real(h), out=update)
        self.xp.add(state, update, out=stage)
        self._residual(stage, update)
        update *= self._real(h)
        stage += update
        state += stage
        state *= self._real(0.5)

    def _stable_dt(self):
        """cfl / max over gas cells of sum_a (|u_a| + c) / dx over the swept axes (and the explicit viscous limit);
        raises when the state lost positivity or is not finite (one host read)."""
        xp = self.xp
        # an unswept axis has no flux difference, so no step limit (no swept axis at all: every axis counts)
        axes = [axis for axis in range(self.ndim) if not self._trivial_axes[axis]] or list(range(self.ndim))
        primitive = self._primitive(self._state, xp.empty_like(self._state))
        gas = self._gas
        rho, pressure = primitive[0], primitive[-1]
        sound = xp.sqrt(xp.maximum(self._real(self._gamma) * pressure / rho, self._real(0.0)))
        rate = self._real(len(axes)) * sound
        for axis in axes:
            rate = rate + xp.abs(primitive[1 + axis])
        big = self._real(np.inf)
        values = [float(value) for value in to_host(xp.stack([
            xp.where(gas, rate, self._real(0.0)).max(), xp.where(gas, rho, big).min(),
            xp.where(gas, pressure, big).min(), xp.where(gas, rate, self._real(0.0)).sum()]))]
        max_rate, rho_min, p_min, total = values
        if not (math.isfinite(total) and rho_min > 0.0 and p_min > 0.0):
            raise RuntimeError(f"{self.type_label} '{self.name}' failed after {self.total_steps} steps: density min "
                               f'{rho_min:.4g}, pressure min {p_min:.4g} (must stay > 0 and finite); lower cfl, or the '
                               'flow has a vacuum / a stronger shock than the start state allows')
        dt = self.cfl * self.dx / max_rate if max_rate > 0.0 else math.inf
        if self._viscosity:
            diffusivity = max(4.0 / 3.0, self._gamma / self.prandtl) * self._viscosity / rho_min
            dt = min(dt, self.cfl / MAX_CFL * VISCOUS_DT_FACTOR * self.dx ** 2 / (2.0 * len(axes) * diffusivity))
        if not math.isfinite(dt):
            raise ValueError(f"{self.type_label} '{self.name}': no wave speed (zero sound speed everywhere)")
        return dt

    def _publish(self):
        """float32 SI fields on the window from the conserved state (0 on solid cells)."""
        xp = self.xp
        primitive = self._primitive(self._state, xp.empty_like(self._state))
        gas = self._gas
        zero = self._real(0.0)
        fields, window = self.fields, self.window
        rho, pressure = primitive[0], primitive[-1]
        speed_squared = xp.zeros(self.window_shape, dtype=self.dtype)
        for axis, name in enumerate(('u_x', 'u_y', 'u_z')[:self.ndim]):
            xp.copyto(getattr(fields, name)[window], xp.where(gas, primitive[1 + axis], zero))
            speed_squared += primitive[1 + axis] * primitive[1 + axis]
        speed = xp.sqrt(speed_squared)
        sound = xp.sqrt(xp.maximum(self._real(self._gamma) * pressure / rho, zero))
        xp.copyto(fields.density[window], xp.where(gas, rho, zero))
        xp.copyto(fields.pressure[window], xp.where(gas, pressure, zero))
        if self.reference_pressure is not None:   # the difference in the state's dtype, then float32
            xp.copyto(getattr(fields, GAUGE_FIELD)[window],
                      xp.where(gas, pressure - self._real(self.reference_pressure), zero))
        xp.copyto(fields.temperature[window], xp.where(gas, pressure / (rho * self._real(self._gas_constant)), zero))
        xp.copyto(fields.u_abs[window], xp.where(gas, speed, zero))
        mach = speed / xp.where(sound > 0.0, sound, self._real(1.0))
        xp.copyto(fields.mach[window], xp.where(gas & (sound > 0.0), mach, zero))

    def _record_probes(self, t):
        for probe in self.probes:
            probe.record(self.fields, t)
