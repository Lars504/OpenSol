"""Compressible ideal-gas flow (Euler, or Navier-Stokes with a viscosity) on the physical window of a 2D Domain or a
Domain3D by a finite-volume method: MUSCL reconstruction of the primitive variables (minmod limiter, first order next
to solids and where the reconstruction loses positivity), HLLC Riemann fluxes, central viscous and conductive face
fluxes (conductivity from a Prandtl number), SSP-RK2 (Heun) time stepping at an adaptive CFL step; float32 state on the
Domain's array module (gpu and cpu backends), kernels in compressible_kernels. Gravity: a well-balanced source
(local isothermal hydrostatic reconstruction of density and pressure, Kaeppeli & Mishra 2014: a discrete isothermal
atmosphere at rest stays at rest to rounding) with hydrostatic ghosts at wall / slip faces. Isothermal (optionally
moving) walls: the conductive flux takes the wall temperature, the Riemann flux the adiabatic mirror.

Mach range: shock-capturing at any Mach number; below Mach ~0.3 the lattice-Boltzmann physics (laminar_flow,
fluid_flow_3d) are the right tool (the acoustic CFL step and the HLLC dissipation, which grows as 1 / Mach relative to
the flow, make this solver slow and diffusive there; it has no low-Mach preconditioning)."""
import math

import numpy as np

from ...core.backend import array_module_of, host_copy, to_host, write_host_into
from ...core.box_values import BoxValues
from ...core.constants import DTYPE, FACES, FACES_3D
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo, PhysicsRenderer
from ...core.solver_base import PhysicsSolver
from .compressible_kernels import (KERNEL_THREADS, MAX_KERNEL_CELLS, N_LIMITS, gas_kernels, gas_parameters, kernel_grid,
                                   limit_blocks)

# MaterialGrid arrays: cells with heat_capacity_ratio > 1 and gas_constant > 0 are gas, the rest solid walls (slip,
# adiabatic; no-slip with a viscosity); 'viscosity' is shared with the lattice-Boltzmann physics (dynamic, Pa s)
GAS_SCHEMA = {'heat_capacity_ratio': 0.0, 'gas_constant': 0.0, 'viscosity': 0.0}
PROBE_QUANTITIES = {'density': 'kg/m^3', 'pressure': 'Pa', 'temperature': 'K', 'u_x': 'm/s', 'u_y': 'm/s',
                    'u_z': 'm/s', 'u_abs': 'm/s', 'mach': '1'}
OUTPUT_FIELDS = ('density', 'u_x', 'u_y', 'u_z', 'u_abs', 'pressure', 'temperature', 'mach')
DEFAULT_CFL = 0.4
MAX_CFL = 0.9              # SSP-RK2 + MUSCL-HLLC: stable up to ~1 per axis sum; margin for the per-step dt estimate
SUBSTEP_SLACK = 0.05       # a runner step up to this fraction over the current CFL step is not split (the runner dt is
                           # the initial state's CFL step: any growth of the wave speed would double the steps);
                           # MAX_CFL (1 + SUBSTEP_SLACK) stays below 1
VISCOUS_DT_FACTOR = 0.5    # explicit diffusion: dt <= VISCOUS_DT_FACTOR / sum_a(2 nu_eff / dx_a^2) (x cfl / MAX_CFL)
_AXIS_NAMES = 'xyz'


class GasFields:
    """Full-grid float32 SI fields (OUTPUT_FIELDS) on array module xp; u_z stays 0 on a 2D domain."""

    def __init__(self, shape, xp):
        self.shape = tuple(shape)
        for name in OUTPUT_FIELDS:
            setattr(self, name, xp.zeros(self.shape, dtype=DTYPE))


class GasRenderer(PhysicsRenderer):
    """Window-shaped float32 fields of a CompressibleFlow; parities of the slip mirror (velocity polar, scalars
    even)."""

    name = 'gas'
    field_infos = {
        'density': FieldInfo('density', 'Density', unit='kg/m^3', cmap='viridis', primary=True, parity='even'),
        'pressure': FieldInfo('pressure', 'Pressure', unit='Pa', cmap='viridis', parity='even'),
        'temperature': FieldInfo('temperature', 'Temperature', unit='K', cmap='inferno', parity='even'),
        'mach': FieldInfo('mach', 'Mach number', unit='1', cmap='viridis', parity='even'),
        'u_abs': FieldInfo('u_abs', 'Flow speed |u|', unit='m/s', cmap='viridis', parity='even'),
        'u_x': FieldInfo('u_x', 'Velocity x', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_x'),
        'u_y': FieldInfo('u_y', 'Velocity y', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_y'),
        'u_z': FieldInfo('u_z', 'Velocity z', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_z'),
    }

    def __init__(self, physics):
        self.physics = physics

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
    periodic faces normal to a gravity component are refused, inflow / outflow / pressure faces normal to it hold no
    hydrostatic ghost (not balanced there). The SI fields are computed when read (`fields`, state(), the renderer, a
    probe) after a step: read them again after every step, a kept array holds the state of the last read."""

    name = 'gas'
    type_label = 'compressible flow'

    def __init__(self, domain, cfl: float = DEFAULT_CFL, prandtl: float = 0.71, gravity_x: float = 0.0,
                 gravity_y: float = 0.0, gravity_z: float = 0.0):
        if not 0.0 < cfl <= MAX_CFL:
            raise ValueError(f'cfl must lie in (0, {MAX_CFL:g}], got {cfl}')
        if not prandtl > 0.0:
            raise ValueError(f'prandtl must be > 0, got {prandtl}')
        gravity = tuple(float(value) for value in (gravity_x, gravity_y, gravity_z))
        if not all(math.isfinite(value) for value in gravity):
            raise ValueError(f'gravity components must be finite, got {gravity}')
        self.cfl = float(cfl)
        self.prandtl = float(prandtl)
        self.gravity = gravity
        self.material_schema = dict(GAS_SCHEMA)
        self.probes = []
        self.runtime_warnings = []
        self.total_steps = 0
        self.n_runner_steps = 0
        self.max_substeps = 0
        self._fields = None
        self._fields_stale = False    # the state is newer than _fields (published by the next read)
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
        padded_shape = tuple(count + 4 for count in self.window_shape)
        if math.prod(padded_shape) > MAX_KERNEL_CELLS:
            raise ValueError(f"{self.type_label} '{self.name}': {math.prod(self.window_shape):.4g} window cells exceed "
                             f'the 32-bit cell index of its kernels ({MAX_KERNEL_CELLS:.4g} cells with the ghost '
                             'layers)')
        if self._fields is None or self._fields.shape != grid_shape or array_module_of(self._fields.density) is not xp:
            self._fields = GasFields(grid_shape, xp)
        self._fields_stale = False
        n_vars = self.ndim + 2
        self.n_vars = n_vars
        self._state = xp.zeros((n_vars,) + self.window_shape, dtype=DTYPE)       # rho, rho u_a, E
        self._stage = xp.zeros_like(self._state)
        self._padded = xp.zeros((n_vars,) + padded_shape, dtype=DTYPE)           # rho, u_a, p with two ghost layers
        self._gas = xp.zeros(self.window_shape, dtype=np.bool_)
        self._gas_padded = xp.ones(padded_shape, dtype=np.bool_)
        self._limit_partials = xp.zeros((limit_blocks(self._gas.size), N_LIMITS), dtype=DTYPE)
        self._window_i32 = tuple(np.int32(count) for count in (self.window_shape + (1,))[:3])
        self._n_box = math.prod(count + 1 for count in self.window_shape)   # face indices of one axis' fluxes
        # set by _refresh_gas (gas, faces and gravity known): kernel variant, its constants, face-flux scratch
        self._kernels = self._params = self._face_kind = self._swept = self._fluxes = None
        self._faces_changed = False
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
            self._fields_stale = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Advance dt in equal SSP-RK2 steps of at most (1 + SUBSTEP_SLACK) x the current CFL step, record probes (they
        publish the SI fields; without one the next read of `fields` does)."""
        if dt is None or not math.isfinite(dt):
            raise ValueError(f"{self.type_label} '{self.name}' steps in time only: run it in a time-dependent study")
        if self._next_dt is None:
            self.finalize()
        if self._faces_changed:   # a set_* face call after finalize
            self._refresh_gas()
            self._next_dt = self._stable_dt()
        t = 0.0 if t is None else float(t)
        n_steps = max(1, math.ceil(dt / (self._next_dt * (1.0 + SUBSTEP_SLACK))))
        h = dt / n_steps
        for _ in range(n_steps):
            self._rk2(h)
        self.total_steps += n_steps
        self.n_runner_steps += 1
        self.max_substeps = max(self.max_substeps, n_steps)
        self._fields_stale = True
        self._next_dt = self._stable_dt()   # health check of the new state (raises on NaN / negative rho or p)
        self._record_probes(t + dt)

    def dt_limit(self) -> float:
        """The CFL step of the initial state (the runner's fixed step; each step sub-cycles to the current CFL)."""
        if self._runner_dt is None:
            self.finalize()
        return self._runner_dt

    @property
    def fields(self) -> GasFields:
        """The SI fields of the current state (published here when a step ran since the last read)."""
        if self._fields_stale:
            self._publish()
        return self._fields

    def state(self) -> dict:
        fields = self.fields
        return {name: getattr(fields, name) for name in OUTPUT_FIELDS}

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
        fields = self.fields
        return {'state': host_copy(self._state), 'fields': {name: host_copy(getattr(fields, name))
                                                           for name in OUTPUT_FIELDS},
                'total_steps': self.total_steps}

    def restore_solution(self, state) -> None:
        write_host_into(self._state, state['state'])
        self._fields_stale = False   # the stored fields belong to the stored state
        for name, values in state['fields'].items():
            write_host_into(getattr(self._fields, name), values)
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
            self._initial = tuple(xp.zeros(self.window_shape, dtype=DTYPE) for _ in range(5))
            self._initial_set = xp.zeros(self.window_shape, dtype=np.bool_)
        for target, value in zip(self._initial, (density, u_x, u_y, u_z, pressure)):
            if isinstance(value, BoxValues):
                value.copy_masked_to(target, mask_window, self.window)
            else:
                xp.copyto(target, xp.asarray(self._window_values(value), dtype=DTYPE), where=mask_window)
        self._initial_set |= mask_window

    def add_probe(self, *cell, component: str = 'density') -> FieldProbe:
        """Record `component` (PROBE_QUANTITIES) at full-grid window cell (ix, iy[, iz]) after every step."""
        if component not in PROBE_QUANTITIES:
            raise ValueError(f"probe component must be one of {list(PROBE_QUANTITIES)}, got {component!r}")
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
        self._faces_changed = True

    def _window_mask(self, mask):
        mask = self.xp.asarray(mask)
        if mask.shape != self._fields.shape:
            raise ValueError(f'initial state mask must be a full-grid {self._fields.shape} array, got {mask.shape}')
        return mask[self.window]

    def _window_values(self, value):
        """A host scalar, or the window part of a full-grid (3D: also (nx, ny, 1)) array / BoxValues."""
        if isinstance(value, BoxValues):
            return value.window_array(self.window)
        if np.ndim(value) == 0:
            return float(value) if array_module_of(value) is np else value
        array = self.xp.asarray(value, dtype=DTYPE)
        if array.shape == self._fields.shape:
            return array[self.window]
        if self.ndim == 3 and array.shape == self._fields.shape[:2] + (1,):
            return array[self.window[0], self.window[1], :]
        raise ValueError(f'values must be a scalar, a full-grid {self._fields.shape} array or BoxValues, got shape '
                         f'{array.shape}')

    def _refresh_gas(self):
        """Gas mask, the one gas's gamma, R and viscosity (host scalars) and what the kernels take of them, the faces
        and gravity; raises for no gas, several gases or faces that do not fit (one host read)."""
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
        self._gamma, self._gas_constant, self._viscosity = values[1], values[3], values[5]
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
                raise ValueError(f"{self.type_label} '{self.name}': periodic {_AXIS_NAMES[axis]} with gravity_"
                                 f'{_AXIS_NAMES[axis]} = {self.gravity[axis]:g} m/s^2: the hydrostatic pressure is not '
                                 'periodic (close those faces with walls)')
        # a one-cell periodic axis: both faces see the same state pair, so its sweep adds exactly 0 (skipped)
        self._trivial_axes = tuple(self.window_shape[axis] == 1 and self.faces[self._axis_faces(axis)[0]][0] ==
                                   'periodic' for axis in range(self.ndim))
        isothermal = [face for face, (kind, _) in self.faces.items() if kind == 'isothermal']
        if isothermal and not self._viscosity:
            raise ValueError(f"{self.type_label} '{self.name}': isothermal walls ({', '.join(isothermal)}) need a gas "
                             'viscosity (heat conduction k = mu c_p / prandtl); without one the gas conducts no heat')
        self._kernels = gas_kernels(self.ndim, self._viscosity != 0.0, any(self.gravity[:self.ndim]))
        params, face_kind = gas_parameters(self._gamma, self._gas_constant, self._viscosity, self.prandtl, self.dx,
                                           self.gravity, self.faces)
        self._params, self._face_kind = xp.asarray(params), xp.asarray(face_kind)
        swept = [axis for axis in range(self.ndim) if not self._trivial_axes[axis]]
        self._swept = np.int32(sum(1 << axis for axis in swept))
        # face-flux scratch (no swept axis: one unused slot, so the kernels always get an array)
        flux_shape = (max(1, len(swept)), self.n_vars) + tuple(count + 1 for count in self.window_shape)
        if self._fluxes is None or self._fluxes.shape != flux_shape:
            self._fluxes = None   # freed before its successor
            self._fluxes = xp.zeros(flux_shape, dtype=DTYPE)
        self._faces_changed = False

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
        one = DTYPE(1.0)
        rho = xp.where(gas, density, one)
        self._state[0] = rho
        kinetic = xp.zeros(self.window_shape, dtype=DTYPE)
        for axis, component in enumerate(velocity):
            moving = xp.where(gas, component, DTYPE(0.0))
            self._state[1 + axis] = rho * moving
            kinetic += moving * moving
        self._state[-1] = xp.where(gas, pressure, one) / DTYPE(self._gamma - 1.0) + DTYPE(0.5) * rho * kinetic
        self._initial = self._initial_set = None
        self._fields_stale = True

    def _rk2(self, h):
        """One SSP-RK2 (Heun) step of size h: U1 = U + h L(U); U = (U + U1 + h L(U1)) / 2; six launches (the
        primitives with their ghosts, the face fluxes and the update per stage)."""
        kernels = self._kernels
        step = DTYPE(h)
        for second, state in enumerate((self._state, self._stage)):
            kernels.primitives(*kernel_grid(self._gas_padded.size), (
                state, self._params, self._face_kind, *self._window_i32, self._padded))
            kernels.fluxes(*kernel_grid(self._n_box), (
                self._padded, self._gas_padded, self._params, self._face_kind, self._swept, *self._window_i32,
                self._fluxes))
            kernels.update(*kernel_grid(self._gas.size), (
                self._fluxes, self._padded, self._gas, self._params, step, np.int32(second), self._swept,
                *self._window_i32, self._state, self._stage))

    def _stable_dt(self):
        """cfl / max over gas cells of sum_a (|u_a| + c) / dx over the swept axes (and the explicit viscous limit);
        raises when the state lost positivity or is not finite (one launch, one host read)."""
        # an unswept axis has no flux difference, so no step limit (no swept axis at all: every axis counts)
        axes = [axis for axis in range(self.ndim) if not self._trivial_axes[axis]] or list(range(self.ndim))
        partials = self._limit_partials
        self._kernels.limits((partials.shape[0],), (KERNEL_THREADS,), (
            self._state, self._gas, self._params, np.int32(sum(1 << axis for axis in axes)), np.int32(self._gas.size),
            partials))
        per_block = to_host(partials).astype(np.float64)
        max_rate, total = float(per_block[:, 0].max()), float(per_block[:, 1].sum())   # a NaN rate reaches the total
        rho_min, p_min = (float(value) for value in per_block[:, 2:].min(axis=0))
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
        """SI fields on the window from the conserved state (0 on solid cells)."""
        fields = self._fields
        offsets = [axis_window.start for axis_window in self.window]
        ny, nz = fields.shape[1], (fields.shape[2] if self.ndim == 3 else 1)
        ox, oy, oz = offsets if self.ndim == 3 else (*offsets, 0)
        self._kernels.publish(*kernel_grid(self._gas.size), (
            self._state, self._gas, self._params, *self._window_i32, *(np.int32(value) for value in
                                                                       (ox, oy, oz, ny, nz)),
            fields.density, fields.u_x, fields.u_y, fields.u_z, fields.u_abs, fields.pressure, fields.temperature,
            fields.mach))
        self._fields_stale = False

    def _record_probes(self, t):
        for probe in self.probes:
            probe.record(self.fields, t)
