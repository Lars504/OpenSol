"""DriftDiffusionPhysics: the PhysicsSolver wrapper of the host drift-diffusion core (materials, doping, ohmic contacts,
gates, generation); device float32 output fields, edge-extended into the PML ring."""
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.box_values import BoxValues
from ...core.circuit import circuit_quantity
from ...core.constants import DTYPE, ELEMENTARY_CHARGE
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.fv_diffusion_3d import edge_extension_views_3d
from ...core.gpu_memory import format_bytes
from ...core.mirror import touch_factor
from ...core.model_check import model_check_of
from ...core.solver_base import SUB_STEPS, PhysicsSolver, quasi_static_step
from ...solvers.direct_estimates import diffusion_size_issue, size_issue
from ...solvers.sparse_direct import HOST_FACTOR_BACK_ENDS, SparseDirectSolver
from ..potential.pyroelectric import PYROELECTRIC_ARRAYS
from .bulk_traps import BULK_TRAPS, INTRINSIC_LEVEL, photon_flux, trap_field_names
from .carrier_models import OPTIONAL_ARRAY_DEFAULTS, OPTIONAL_ARRAYS, CarrierModels
from .circuit_drive import CircuitDrive
from .drift_diffusion import COMPONENTS, DriftDiffusionSystem, thermal_voltage
from .drift_diffusion_3d import DriftDiffusionSystem3D
from .geiger import GeigerMode
from .illumination import ILLUMINATION_SCALARS
from .light_emission import AMPLIFIER, LASER, LED, LightEmission, mode_axis
from .quantum_well_layer import QuantumWellLayer, WellLaw, spectra, subbands
from .renderer import (QUANTUM_FIELD_INFOS, SEMICONDUCTOR_3D_FIELD_INFOS, SEMICONDUCTOR_FIELD_INFOS,
                       TRIGGER_FIELD_INFOS, SemiconductorRenderer, SemiconductorRenderer3D)
from .small_signal import SmallSignalAnalysis
from .stress_effects import STRESS_ARRAYS, STRESS_SLOT_ROWS
from .surface_states import INTERFACE_TRAPS, SURFACE_RECOMBINATION
from .terminal_currents import LOST_CURRENT, UNRESOLVED
from .transient import TIME_SCHEMES, TransientIntegrator
from .travelling_light import TravellingLight

# MaterialGrid arrays of the drift-diffusion vocabulary (eps_dc_xx / _yy / _zz shared with electrostatics, same
# default; eps_dc_zz read only by a 3D model, 2D ignores it as electrostatics does).
SEMICONDUCTOR_SCHEMA = {
    'eps_dc_xx': 1.0, 'eps_dc_yy': 1.0, 'eps_dc_zz': 1.0,
    'n_intrinsic': 0.0, 'mobility_n': 0.0, 'mobility_p': 0.0,
    'lifetime_n': 1e-6, 'lifetime_p': 1e-6, 'radiative_recombination': 0.0,
}
# Material property -> MaterialGrid arrays it writes (isotropic entries expand to their components).
SEMICONDUCTOR_PROPERTY_ARRAYS = {
    'eps_dc': ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz'), 'eps_dc_xx': ('eps_dc_xx',), 'eps_dc_yy': ('eps_dc_yy',),
    'eps_dc_zz': ('eps_dc_zz',),
    'n_intrinsic': ('n_intrinsic',), 'mobility_n': ('mobility_n',), 'mobility_p': ('mobility_p',),
    'lifetime': ('lifetime_n', 'lifetime_p'), 'lifetime_n': ('lifetime_n',), 'lifetime_p': ('lifetime_p',),
    'radiative_recombination': ('radiative_recombination',),
    **{name: (name,) for name in OPTIONAL_ARRAYS},   # carrier-model arrays (optional_material_schema)
    **{name: (name,) for name in STRESS_ARRAYS},   # read by the coupling solid_semiconductor_stress alone
    **{name: (name,) for name in PYROELECTRIC_ARRAYS},   # read with the feature pyroelectric_polarization
}
# optional_material_schema of drift_diffusion: array -> (default, trigger properties); allocated only when a material sets
# it. Densities of states default 0 and band gaps 0 (rejected where the models read them: carrier_models.band_parameters);
# energies and affinities 0 (validation requires every semiconductor material to set what the models read); temperature
# law coefficients the 'unset' values thermal_models.check_law_values rejects.
OPTIONAL_SEMICONDUCTOR_SCHEMA = {name: (OPTIONAL_ARRAY_DEFAULTS.get(name, 0.0), (name,)) for name in OPTIONAL_ARRAYS}
GENERATION_SLOT = 'generation'
PYROELECTRIC_FEATURE = 'pyroelectric_polarization'
LATTICE_TEMPERATURE_SLOT = 'lattice_temperature'   # [K], absolute (heat T); no state field, None until written
DEFAULT_MAXIMUM_TEMPERATURE = 1000.0   # K: a coupled lattice temperature above it raises (thermal runaway)
# scalars of temperature_laws: the hottest semiconductor cell, the heat of the last solve or step, sum(I V)
THERMAL_SCALARS = ('lattice_temperature_max', 'dissipated_power', 'terminal_power')
_BALANCE_TOLERANCE = 1e-2        # heat + light against sum(I V): relative, plus
_BALANCE_ROUND_OFF = 1e-7        # this x the gross contact currents x the voltage span (near-equilibrium cancellation)
_BALANCE_TEXT = ('the heat of the semiconductor does not match the electrical power of its contacts (sum of current x '
                 'voltage); tighten the drift_diffusion tolerance')
CONTACT_CURRENT_PREFIX = 'current_'   # scalar current_<contact> [A/m; A when axisymmetric] (E5)
GATE_CHARGE_PREFIX = 'charge_'        # scalar charge_<gate> [C/m; C when axisymmetric] (E5)
# scalars <prefix><light_emission feature>: prefix -> key of light_report (light_scalar_prefixes: those of a mode)
LIGHT_SCALARS = {'light_power_': 'output_power', 'modal_gain_': 'modal_gain',
                 'quantum_efficiency_': 'internal_quantum_efficiency', 'amplifier_gain_': 'amplifier_gain'}
# scalars <prefix><quantum_well feature>: prefix -> key of QuantumWellLayer.report
WELL_SCALARS = {'transition_energy_': 'transition_energy', 'transition_wavelength_': 'transition_wavelength',
                'transparency_density_': 'transparency_density'}
# scalars <prefix><geiger_mode feature>: prefix -> key of geiger_report (breakdown_voltage_: with a terminal only)
GEIGER_SCALARS = {'ionization_integral_': 'ionization_integral', 'trigger_probability_': 'trigger_probability',
                  'dark_count_rate_': 'dark_count_rate', 'light_count_rate_': 'light_count_rate',
                  'detection_probability_': 'detection_probability', 'breakdown_voltage_': 'breakdown_voltage'}
# scalars <prefix><surface feature> per feature type (surface_states): q x pairs per second; trapped charge, q x captures
SURFACE_SCALARS = {SURFACE_RECOMBINATION: ('surface_current_',), INTERFACE_TRAPS: ('trapped_charge_', 'trap_current_'),
                   BULK_TRAPS: ('trapped_charge_', 'trap_current_')}
SOLVED_FIELDS = tuple(name for name in SEMICONDUCTOR_FIELD_INFOS if not name.startswith('generation'))
SOLVED_FIELDS_3D = SOLVED_FIELDS + tuple(SEMICONDUCTOR_3D_FIELD_INFOS)
TIME_STEPPING_MODES = ('quasi_static', 'transient')
PROBE_COMPONENTS = {'V': 'V', 'N': '1/m^3', 'P': '1/m^3'}   # transient_probe quantities (site values) and units
_SMALLER_MODEL = 'coarsen the mesh or shrink the domain'


def light_scalar_prefixes(mode, travelling=False) -> tuple:
    """LIGHT_SCALARS prefixes a light_emission of `mode` reports: an LED has no mode gain, an amplifier an output and a
    gain (output / input power) only when its light travels along the device."""
    absent = {LED: ('modal_gain_', 'amplifier_gain_'), LASER: ('amplifier_gain_',),
              AMPLIFIER: () if travelling else ('light_power_', 'amplifier_gain_')}[mode]
    return tuple(prefix for prefix in LIGHT_SCALARS if prefix not in absent)


def _is_number(value) -> bool:
    """True for a plain real number (a followed parameter value), False for None, arrays and field expressions."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _finite_float(value, label, unit='V') -> float:
    """float(value); ValueError when it is not a finite number."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'{label} must be a finite number [{unit}], got {value!r}')
    return number


def _masked_doping(mask_window, donors, acceptors):
    """(N_D, N_A) flat window arrays [1/m^3] of scalar / window-array donors and acceptors under the flat mask."""
    return (np.where(mask_window, np.ravel(np.asarray(donors, dtype=np.float64)), 0.0),
            np.where(mask_window, np.ravel(np.asarray(acceptors, dtype=np.float64)), 0.0))


def linear_size_issue(back_end, window_cells_x, window_cells_y, window_cells_z=None, components=COMPONENTS):
    """direct_estimates.size_issue of the coupled system (components = 3 unknowns per window cell, + 1 per quantum
    potential; cusolver_qr sized as a (wx, 3 wy)
    grid, the interleaved index order, so its band estimate can be up to 3x low); 3D (window_cells_z given): cusolver_qr
    refused, SuperLU's 3D rule on the 3 n unknowns (diffusion_size_issue: n^(4/3) fill); cuDSS, MUMPS and PARDISO have
    none (direct_estimates.SELF_GUARDED_BACK_ENDS); None, ('warning', text) or ('error', text). CPU only."""
    if window_cells_z is not None:
        if back_end == 'cusolver_qr':
            return 'error', ("the sparse_direct back end 'cusolver_qr' needs a 2D tensor mesh (a grid index order); in "
                             "3D use Automatic or back_end 'auto' / 'scipy_splu' / cuDSS")
        unknowns = components * window_cells_x * window_cells_y * window_cells_z
        return diffusion_size_issue(unknowns, dimensions=3, back_end=back_end,
                                    unknowns_label=f'unknowns ({components} per window voxel: potential, electrons, '
                                                   f"holes{', quantum potentials' if components > COMPONENTS else ''})")
    if back_end in HOST_FACTOR_BACK_ENDS:
        return size_issue(back_end, window_cells_x, window_cells_y, False, False, unknowns_per_cell=components,
                          remedy=_SMALLER_MODEL)
    return size_issue(back_end, window_cells_x, components * window_cells_y, False, False)


@dataclass(frozen=True, eq=False)
class ContactRegion:
    """Runtime object of an ohmic_contact feature; its live voltage is contact_voltage(region) (no build copy here: a
    reused sweep build changes it)."""
    name: str
    index: int


@dataclass(frozen=True, eq=False)
class GateRegion:
    """Runtime object of a gate feature; its live voltage is gate_voltage(region)."""
    name: str
    index: int


@dataclass(eq=False)
class TemperatureRamp:
    """Lattice temperature [K] (window / per element, float64) of a running transient: `before` at `start` [s], linear
    in time to `after` at `end`, then constant."""
    start: float
    end: float
    before: np.ndarray
    after: np.ndarray

    def share(self, t) -> float:
        """0 at start ... 1 from end on."""
        if t >= self.end:
            return 1.0
        return max((t - self.start) / (self.end - self.start), 0.0)

    def at(self, share):
        if share <= 0.0 or share >= 1.0:
            return self.before if share <= 0.0 else self.after
        return self.before + share * (self.after - self.before)


@dataclass(eq=False)
class SiteProbe:
    """transient_probe: V [V], N or P [1/m^3] of one site (tensor: the window cell of the point; triangles: its mesh
    node) after every solve (quasi_static) or every accepted transient step."""
    site: int
    component: str
    times: list
    values: list


class DriftDiffusionPhysics(PhysicsSolver):
    """Stationary drift-diffusion (Poisson + electron / hole continuity) on the physical window of a tensor Domain: 2D
    planar or axisymmetric (r, z), or a 3D Cartesian Domain3D (DriftDiffusionSystem3D: currents in A, charges in C);
    re-solves (Newton with continuation) only after a material, doping or generation change."""

    name = 'semiconductor'
    dimensions = 2               # 3 on a Domain3D (prepare)
    long_step = SUB_STEPS        # a transient step integrates adaptively in steps of at most time_step
    variable_time_step = True
    rate_slots = (GENERATION_SLOT,)
    mirror_faces = frozenset()   # model mirror faces on the window edge (set_mirror_faces): held totals join images

    def __init__(self, domain, temperature=300.0, linear_solver='auto', tolerance=1e-8, max_newton_iterations=50,
                 max_bias_step=0.1, axisymmetric=False, carrier_models=None, time_stepping='quasi_static',
                 time_scheme='bdf2', time_step=0.0, time_tolerance=1e-3, absolute_density=0.0, initial_time_step=0.0,
                 temperature_laws=False, thickness=None, ac_generation_factor=0.0, quantum_model=None):
        if not (tolerance > 0.0 and int(max_newton_iterations) >= 1 and max_bias_step > 0.0):
            raise ValueError(f'need tolerance > 0, max_newton_iterations >= 1 and max_bias_step > 0, got {tolerance}, '
                             f'{max_newton_iterations}, {max_bias_step}')
        if time_stepping not in TIME_STEPPING_MODES or time_scheme not in TIME_SCHEMES:
            raise ValueError(f'time_stepping must be one of {TIME_STEPPING_MODES} and time_scheme one of '
                             f'{TIME_SCHEMES}, got {time_stepping!r}, {time_scheme!r}')
        # transient: carrier continuity in time (transient.TransientIntegrator) with dt_limit = time_step, the
        # largest step and the runner's synchronisation step; quasi_static: re-solves of the steady state
        self.transient = time_stepping == 'transient'
        if self.transient and not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f"drift_diffusion time_stepping 'transient' needs a finite time_step > 0 s, got "
                             f'{time_step!r}')
        self.time_scheme = time_scheme
        self.time_step = float(time_step)
        self.time_tolerance = float(time_tolerance)
        self.absolute_density = float(absolute_density)
        self.initial_time_step = float(initial_time_step)
        self.integrator = None        # transient.TransientIntegrator of the run (from the stationary state at its start)
        self.time = 0.0               # time of the fields [s]
        self.contact_waveforms = []   # transient.Waveform per contact (index order) or None (a fixed voltage)
        self.gate_waveforms = []
        self._generation_waveforms = []   # [window-shaped host float64 rate, Waveform] per time-varying generation
        self._generation_static = None    # host window copy of generation_ext without them (first _apply_generation)
        self._generation_factors = None   # waveform values of the generation_ext written last
        self._site_generation = None      # (constant part, per waveform) per-site generation of the transient inputs
        self.probes = []                  # SiteProbe per transient_probe feature
        # external_circuit: its core.circuit.FieldCircuit (port_form 'admittance'), set by the feature; the names of the
        # contacts and gates it drives (add_ohmic_contact(circuit=True), ...); depth [m] of a planar 2D device in its
        # amperes (results stay per metre)
        self.circuit = None
        self._circuit_terminals = []
        if thickness is not None and not (math.isfinite(thickness) and thickness > 0.0):
            raise ValueError(f'thickness must be > 0 m, got {thickness!r}')
        self.thickness = thickness
        # frequency_response: modulation of the coupled generation slot [1] and of the features (window host float64)
        self.ac_generation_factor = _finite_float(ac_generation_factor, 'ac_generation_factor', '1')
        self._generation_ac = None
        self.light_name = None        # the light_emission feature (its LightEmission: system.light)
        self._light_profile = None    # its mode profile: ((centre, widths) or None, window intensity or None)
        self._light_axis = 2          # axis its light travels along (3D)
        self.geiger_name, self.photon_rate = None, None   # the geiger_mode feature, its incident photons
        self.well_name = None         # the quantum_well feature (its QuantumWellLayer: system.well)
        self.axisymmetric = bool(axisymmetric)   # (r, z): x = r from the window's x_lo edge; Session ring-weights on it
        self.material_schema = dict(SEMICONDUCTOR_SCHEMA)
        self.temperature = float(temperature)
        self.thermal_voltage = thermal_voltage(self.temperature)
        # statistics / ionisation / band model (carrier_models.CarrierModels; None: Boltzmann, full ionisation, n_i)
        self.carrier_models = CarrierModels() if carrier_models is None else carrier_models
        self.quantum_model = quantum_model   # density_gradient.QuantumModel, None: no quantum correction
        # thermal_models laws at the lattice temperature: `temperature`, or the coupled lattice_temperature slot (host
        # float32 K on the full grid / per element, None before the first transfer)
        self.temperature_laws = bool(temperature_laws)
        self.lattice_temperature = None
        self.maximum_temperature = DEFAULT_MAXIMUM_TEMPERATURE   # K (the coupling's parameter)
        # running transient: the TemperatureRamp to the last temperature that arrived (None: constant), its share the
        # system's inputs hold, the time of the last arrival and the (materials, generation) of the last set_inputs
        self._temperature_ramp = None
        self._ramp_share = None
        self._temperature_time = None
        self._ramp_inputs = None
        # self-heating coupling (enable_heat_source): (radiative_escape, peltier) per reader; transient: heat [J/m; J]
        # per site since _heat_start [s] up to _heat_time, and the heat power of the step that ended there
        self._heat_readers = []
        self._heat_energy = None
        self._heat_power = None
        self._heat_start = self._heat_time = 0.0
        # the build's 'linear' sparse_direct solver (ctx.solvers); a back_end choice (scripts) makes a private one,
        # whose counters work_counters then reports
        self._owns_linear_solver = not isinstance(linear_solver, SparseDirectSolver)
        self.linear_solver = (SparseDirectSolver(back_end=linear_solver, backend=domain.backend.name)
                              if self._owns_linear_solver else linear_solver)
        self._finalized = False
        self._newton_settings = (float(tolerance), int(max_newton_iterations), float(max_bias_step))
        self.contacts = []
        self.gates = []
        # small-signal AC drive [V] per contact / gate (index order) and the frequency_response state
        self.contact_ac_voltages = []
        self.gate_ac_voltages = []
        self.small_signal = None          # small_signal.SmallSignalAnalysis of the DC state (reset_frequency_response)
        self.small_signal_points = []     # small_signal.SmallSignalPoint per solved frequency
        self._small_signal_seconds = 0.0
        self.noise_terminals = []         # contact / gate names whose current noise a sweep solves (request_noise)
        # per add_doping: [flat window mask, donors, acceptors, (N_D, N_A) window arrays] (host; set_doping)
        self._doping_parts = []
        self._starts_dark = False   # while solve_start solves without the coupled generation
        self._trap_waveforms = []   # (bulk_traps SurfaceFeature, transient.Waveform of its light)
        self.illuminations = []   # illumination.IlluminatedRegion per illumination feature
        self._surfaces = []   # surface_states.SurfaceFeature per add_surface
        self.n_solves = 0
        self.fields = None
        self.system = None
        self._dirty = True
        self._solve_seconds = 0.0
        self.prepare(domain)
        self.system.set_carrier_models(self.carrier_models)
        self.system.temperature_laws = self.temperature_laws
        if quantum_model is not None:
            if not self.system.supports_density_gradient:
                raise ValueError(f"drift_diffusion '{self.name}': the density-gradient quantum correction works on "
                                 'tensor meshes only')
            self.system.quantum_model = quantum_model

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the material arrays, allocate the full-grid fields and the window system (features come later)."""
        self._check_first_prepare()
        self.domain = domain
        self.xp = domain.xp   # numpy (cpu backend) or cupy: the output fields; the system is host float64 anyway
        self.dimensions = int(getattr(domain, 'dimensions', 2))
        if self.dimensions == 3 and self.axisymmetric:
            raise ValueError(f"drift_diffusion '{self.name}': a 3D domain is Cartesian (geometry 'planar'), not "
                             'axisymmetric')
        if self.dimensions == 3 and domain.coordinates.grid != 'cartesian':
            raise ValueError(f"drift_diffusion '{self.name}': a 3D domain must be Cartesian (got a "
                             f"'{domain.coordinates.grid}' sector)")
        domain.materials.add_properties(self.material_schema)
        self.grid_shape = tuple(domain.materials.shape)
        self.window = tuple(slice(*window.indices(count)[:2]) for window, count in
                            zip(domain.physical_window(), self.grid_shape))
        self.window_shape = tuple(window.stop - window.start for window in self.window)
        infos = {**SEMICONDUCTOR_FIELD_INFOS, **(SEMICONDUCTOR_3D_FIELD_INFOS if self.dimensions == 3 else {}),
                 **({} if self.quantum_model is None else QUANTUM_FIELD_INFOS)}
        self.fields = {name: self.xp.zeros(self.grid_shape, dtype=DTYPE) for name in infos}
        widths = [np.asarray(width)[window] for width, window in zip(domain.cell_widths(), self.window)]
        tolerance, max_iterations, max_bias_step = self._newton_settings
        label = lambda: f"drift_diffusion '{self.name}'"   # noqa: E731
        if self.dimensions == 3:
            self.system = DriftDiffusionSystem3D(*widths, label=label, tolerance=tolerance,
                                                 max_newton_iterations=max_iterations, max_bias_step=max_bias_step,
                                                 linear_solver=self.linear_solver)
        else:
            self.system = DriftDiffusionSystem(*widths, label=label, tolerance=tolerance,
                                               max_newton_iterations=max_iterations, max_bias_step=max_bias_step,
                                               axisymmetric=self.axisymmetric, linear_solver=self.linear_solver)
        self.system.iteration_physics = lambda: self.name
        self.system.model_check = model_check_of(domain)
        solved = SOLVED_FIELDS_3D if self.dimensions == 3 else SOLVED_FIELDS
        if self.quantum_model is not None:
            solved += tuple(QUANTUM_FIELD_INFOS)
        self._pml_copies = [pair for name in solved for pair in edge_extension_views_3d(self.fields[name], self.window)]
        self._dirty = True

    def finalize(self) -> None:
        """Resolve the linear back end (ValueError for 'scipy_splu' without scipy, or a window over its size limit)."""
        self.linear_solver.hint_unknowns(self._unknowns_per_site * self.system.n_cells)
        issue = linear_size_issue(self.linear_solver.back_end, *self.system.shape,   # 3D: (wx, wy, wz)
                                  components=self._unknowns_per_site)
        if issue is not None and issue[0] == 'error':
            raise ValueError(issue[1])
        self._connect_circuit()
        self._check_wells()
        self._finalized = True
        self._dirty = True

    @property
    def _unknowns_per_site(self) -> int:
        """Unknowns per site of the coupled system: potential, electrons, holes and the quantum potentials."""
        return COMPONENTS + (0 if self.quantum_model is None else len(self.quantum_model.suffixes))

    def materials_changed(self, names) -> None:
        if not set(self._material_names()).isdisjoint(names):
            self._dirty = True

    def _material_names(self) -> tuple:
        """MaterialGrid arrays the system reads: the schema + the allocated optional carrier-model arrays
        (carrier_models.OPTIONAL_ARRAYS; carrier_models.band_parameters raises for a required one that is missing)."""
        allocated = set(self.domain.materials.property_names())
        optional = OPTIONAL_ARRAYS + (PYROELECTRIC_ARRAYS if self.system.pyroelectric_features else ())
        return tuple(self.material_schema) + tuple(name for name in optional if name in allocated)

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """quasi_static: inputs (waveforms) at t, then solve when an input changed since the last solve (always at the
        first call); probes at t. transient: integrate [t, t + dt] (the first step from the stationary state at t); dt
        None / inf solves the stationary state (stationary studies) or, after transient steps, keeps the last one (the
        end-of-run flush)."""
        t = 0.0 if t is None else float(t)
        if self.transient and dt is not None and math.isfinite(dt):
            self._advance_transient(t, t + float(dt))
            return
        if self.transient and self.integrator is not None and not self._dirty:
            return   # end-of-run flush: the fields and probes are those of the last accepted step
        if self.circuit is not None:
            if dt is not None and math.isfinite(dt):
                raise RuntimeError(f"drift_diffusion '{self.name}': an external_circuit follows time only with "
                                   "time_stepping 'transient' (quasi_static has no capacitor or inductor currents)")
            if self.system.circuit_drive is not None:
                self.system.circuit_drive.time = None   # the sources' DC values
        self._apply_waveforms(t)
        self.time = t
        quasi_static_step(t, dt, self._dirty or self.n_solves == 0, self._solve, self._record_probes)

    def set_time_step(self, time_step) -> None:
        self.time_step = float(time_step)
        if self.integrator is not None:
            self.integrator.change_max_step(self.time_step)

    def dt_limit(self) -> float:
        """transient: time_step (the largest internal step; the adaptive steps land on it); else inf."""
        return self.time_step if self.transient else math.inf

    def state(self) -> dict:
        """Full-grid float32 fields (window values edge-extended into the PML ring; generation slots as given)."""
        return dict(self.fields)

    def inject_source(self, name: str, array) -> None:
        if name == LATTICE_TEMPERATURE_SLOT:
            self._inject_lattice_temperature(array)
            return
        if name in STRESS_SLOT_ROWS:
            self._inject_stress_effect(name, array)
            return
        if name != GENERATION_SLOT:
            raise ValueError(f"drift_diffusion '{self.name}' accepts sources '{GENERATION_SLOT}', "
                             f"'{LATTICE_TEMPERATURE_SLOT}' and, on triangles, {', '.join(STRESS_SLOT_ROWS)}; got "
                             f"'{name}'")
        self.xp.copyto(self.fields[GENERATION_SLOT], self.xp.asarray(array, dtype=DTYPE))
        self._dirty = True

    def _inject_stress_effect(self, name, array) -> None:
        raise ValueError(f"drift_diffusion '{self.name}': stress effects ('{name}') need a planar triangle mesh")

    def _inject_lattice_temperature(self, array) -> None:
        """Lattice temperature [K] of the next solves (full grid / per element); an unchanged one keeps the solution. In
        a running transient the carriers' temperature moves to it (_start_ramp) without a restart. RuntimeError without
        temperature_laws (validation refuses it)."""
        if not self.temperature_laws:
            raise RuntimeError(f"drift_diffusion '{self.name}': a coupled lattice temperature needs temperature_laws")
        values = np.array(to_host(array), dtype=np.float32)
        if values.shape != tuple(self.grid_shape):
            raise ValueError(f"drift_diffusion '{self.name}': lattice_temperature must have the shape "
                             f'{tuple(self.grid_shape)}, got {values.shape}')
        if self.integrator is not None:
            self.lattice_temperature = values
            self._start_ramp()
        elif self.lattice_temperature is None or not np.array_equal(values, self.lattice_temperature):
            self.lattice_temperature = values
            self._dirty = True

    def _start_ramp(self) -> None:
        """A temperature arrived at the time the carriers have reached: from now on it moves linearly from its value
        there to the new one, over the time since the previous arrival (one coupling interval), so it lags the heat
        solver by about one interval, never leaves the range of the temperatures that arrived and never jumps (a jump of
        the contact potentials would drive a displacement current that no device has)."""
        system, now = self.system, self.integrator.t
        n_intrinsic = np.asarray(to_host(self.domain.materials.n_intrinsic[self.window]), dtype=np.float64).ravel()
        after = self._lattice_window(n_intrinsic)
        ramp, interval = self._temperature_ramp, now - self._temperature_time
        if interval <= 0.0:   # a second arrival at the same time replaces the first
            interval = self.time_step if ramp is None or ramp.end <= now else ramp.end - now
        before = system.lattice_temperature   # of the last accepted stage
        if before is None:
            before = np.full(after.shape, self.temperature)
        if system.held_scale is None:
            system.held_scale = system.scale
        unchanged = np.array_equal(before, after)
        self._temperature_ramp = None if unchanged else TemperatureRamp(now, now + interval, before, after)
        self._ramp_share = 0.0
        self._temperature_time = now

    def _apply_ramp(self, t) -> None:
        """The system's inputs at the lattice temperature of time t (TransientIntegrator.before_stage)."""
        ramp = self._temperature_ramp
        if ramp is None:
            return
        share = ramp.share(t)
        if share != self._ramp_share:
            self.system.lattice_temperature = ramp.at(share)
            self.system.set_inputs(*self._ramp_inputs, self.thermal_voltage)
            self._ramp_share = share

    def _lattice_window(self, n_intrinsic):
        """The coupled lattice temperature as system.set_inputs takes it (flat window float64), None without one;
        RuntimeError above maximum_temperature in a semiconductor cell (n_intrinsic > 0, flat window)."""
        if self.lattice_temperature is None:
            return None
        values = self.lattice_temperature[self.window].ravel().astype(np.float64)
        semiconductor = n_intrinsic > 0.0
        hottest = float(np.max(values[semiconductor])) if np.any(semiconductor) else 0.0
        if hottest > self.maximum_temperature:
            raise RuntimeError(
                f"drift_diffusion '{self.name}': the lattice temperature reached {hottest:.5g} K, above the "
                f'maximum_temperature {self.maximum_temperature:.5g} K: thermal runaway (the heat grows faster with '
                'temperature than the cooling removes it, so no steady state exists at this bias) or a missing heat '
                'sink. Lower the voltage, cool the device better, or raise maximum_temperature if such a temperature '
                'is meant')
        return values

    def renderer(self):
        return SemiconductorRenderer3D(self) if self.dimensions == 3 else SemiconductorRenderer(self)

    # --- feature API ------------------------------------------------------------

    def add_doping(self, mask, donors, acceptors) -> int:
        """Add donors - acceptors [1/m^3] (scalars or full-grid arrays) on the window cells under mask; returns the
        handle for set_doping."""
        mask_window = self._host_window_mask(mask, 'doping').ravel()
        donors, acceptors = self._host_window_values(donors), self._host_window_values(acceptors)
        arrays = _masked_doping(mask_window, donors, acceptors)
        self.system.add_doping(*arrays)
        self._doping_parts.append([mask_window, donors, acceptors, arrays])   # host data (set_doping)
        self._dirty = True
        return len(self._doping_parts) - 1

    def set_doping(self, handle, donors=None, acceptors=None) -> None:
        """New uniform donors / acceptors [1/m^3] of an add_doping handle (a reused sweep build; None or a non-number
        keeps the build value): the net doping is summed again in feature order (as the build) and the next solve
        starts cold (the equilibrium moved)."""
        part = self._doping_parts[handle]
        _, old_donors, old_acceptors, _ = part
        donors = float(donors) if _is_number(donors) else old_donors
        acceptors = float(acceptors) if _is_number(acceptors) else old_acceptors
        if not all(np.all(np.isfinite(value) & (np.asarray(value) >= 0.0)) for value in (donors, acceptors)):
            raise ValueError(f"drift_diffusion '{self.name}': donors and acceptors must be finite and >= 0 [1/m^3], "
                             f'got {donors!r}, {acceptors!r}')
        self._replace_doping(part, donors, acceptors)

    def set_doping_profile(self, handle, donors, acceptors) -> None:
        """New donors / acceptors [1/m^3] (scalars or full-grid arrays) of an add_doping handle, as set_doping."""
        self._replace_doping(self._doping_parts[handle], self._host_window_values(donors),
                             self._host_window_values(acceptors))

    def _replace_doping(self, part, donors, acceptors) -> None:
        part[1:] = [donors, acceptors, _masked_doping(part[0], donors, acceptors)]
        self.system.clear_doping()
        for _, _, _, arrays in self._doping_parts:
            self.system.add_doping(*arrays)
        self.system.forget_converged_state()
        self._dirty = True

    def add_surface(self, kind, name, mask, outer_faces, values) -> int:
        """Add a surface feature (surface_states: interface_charge, surface_recombination, interface_traps with its
        values) on the surface of the semiconductor under mask; returns the handle for set_surface."""
        self._surfaces.append(self.system.add_surface_feature(
            kind, name, self._host_window_mask(mask, kind).ravel(), outer_faces, values))
        self._dirty = True
        return len(self._surfaces) - 1

    def add_bulk_traps(self, name, mask, values, light=None) -> int:
        """Traps in the volume of the semiconductor under mask (surface_states.SurfaceFeature values of bulk_traps);
        light: (photo-ionisation cross sections sigma_n, sigma_p [m^2] (None: 0), intensity [W/m^2] (scalar or full-grid
        array), vacuum wavelength [m], transient.Waveform of a factor of the intensity); returns the handle for
        set_surface. A level measured from a band edge and field-assisted release read N_c, N_v of the material."""
        values = dict(values)
        system = self.system
        if light is not None:
            sigma_n, sigma_p, intensity, wavelength, waveform = light
            flux = photon_flux(self._host_window_values(intensity), float(wavelength))
            flux = np.broadcast_to(flux, self.window_shape).ravel()
            for key, sigma in (('photon_rate_n', sigma_n), ('photon_rate_p', sigma_p)):
                values[key] = None if sigma is None else float(sigma) * flux
        if values['level_reference'] != INTRINSIC_LEVEL or values.get('release_permittivity') is not None:
            system.absolute_bands = True
        handle = self.add_surface(BULK_TRAPS, name, mask, False, values)
        if light is not None:
            self._surfaces[handle].light = waveform(self.time)
            if waveform.varies:
                self._trap_waveforms.append((self._surfaces[handle], waveform))
        self._add_result_fields(trap_field_names(len(system.bulk_trap_features)))
        return handle

    def add_pyroelectric_polarization(self, mask, reference_temperature) -> None:
        """P = p (T - reference_temperature [K]) in the cells under mask, p the material arrays pyroelectric_x / _y / _z
        on the model axes, T the coupled lattice temperature (none: the setting temperature)."""
        self.system.pyroelectric_features.append((self._host_window_mask(mask, PYROELECTRIC_FEATURE).ravel(),
                                                  float(reference_temperature)))
        self._dirty = True

    def set_surface(self, handle, **values) -> None:
        """New values of an add_surface handle (a reused sweep build; None keeps the build value)."""
        self._surfaces[handle].values.update({name: value for name, value in values.items() if value is not None})
        self._dirty = True

    def set_auger_recombination(self, mask, electron_coefficient, hole_coefficient) -> None:
        """Auger coefficients C_n, C_p [m^6/s] (host float64 scalars, never the float32 MaterialGrid) under mask."""
        if not (electron_coefficient >= 0.0 and hole_coefficient >= 0.0):
            raise ValueError(f"drift_diffusion '{self.name}': Auger coefficients must be >= 0, got "
                             f'{electron_coefficient}, {hole_coefficient}')
        self.system.set_auger(self._host_window_mask(mask, 'auger_recombination').ravel(), float(electron_coefficient),
                              float(hole_coefficient))
        self._dirty = True

    def set_doping_mobility(self, mask, model, electron_coefficients=None, hole_coefficients=None) -> None:
        """Doping-dependent low-field mobilities (carrier_models.doping_mobility model of N_D + N_A) replacing the
        material mobility_n / _p under mask (a later feature takes shared cells); caughey_thomas coefficients
        (mu_min, mu_max, N_ref, alpha) per carrier, None = silicon."""
        self.system.set_doping_mobility(self._host_window_mask(mask, 'doping_dependent_mobility').ravel(), model,
                                        electron_coefficients, hole_coefficients)
        self._dirty = True

    def set_field_mobility(self, mask, saturation_velocity_n, saturation_velocity_p, beta_n, beta_p) -> None:
        """Caughey-Thomas high-field saturation mu = mu0 / (1 + (mu0 E / v_sat)^beta)^(1 / beta) on the faces between
        cells (nodes) under mask (a later feature takes shared cells)."""
        self.system.set_field_mobility(self._host_window_mask(mask, 'field_dependent_mobility').ravel(),
                                       float(saturation_velocity_n), float(saturation_velocity_p), float(beta_n),
                                       float(beta_p))
        self._dirty = True

    def set_impact_ionization(self, mask, model, coefficients=None) -> None:
        """Edge-based impact ionisation G = (alpha_n |J_n| + alpha_p |J_p|) / q (carrier_models.IMPACT_MODELS model;
        coefficients (a_n, b_n, a_p, b_p), None = silicon) on the faces between free cells under mask; tensor meshes."""
        self.system.set_impact_ionization(self._host_window_mask(mask, 'impact_ionization').ravel(), model,
                                          coefficients)
        self._dirty = True

    def set_geiger_mode(self, name, mask, model, coefficients=None, terminal=None, photon_rate=None) -> str:
        """Avalanche trigger probabilities, dark counts and detected light of every solved state (geiger.GeigerMode)
        with impact ionisation coefficients (as set_impact_ionization) of the cells under mask that act on this
        evaluation alone; terminal: name of the contact or gate whose breakdown voltage the ramp finds; photon_rate:
        incident photons [1/s; planar 2D 1/(s m)] of the detection probability (None: per absorbed pair)."""
        label = f"drift_diffusion '{self.name}': geiger_mode '{name}'"
        if self.system.geiger is not None:
            raise ValueError(f'{label}: a device has one geiger_mode feature (several domains can be selected)')
        if self.transient:
            raise ValueError(f"{label} evaluates steady states: time_stepping 'quasi_static'")
        self.system.geiger = GeigerMode(self._host_window_mask(mask, 'geiger_mode').ravel(), model, coefficients,
                                        terminal)
        self.geiger_name, self.photon_rate = name, photon_rate
        self._add_result_fields(TRIGGER_FIELD_INFOS)
        self._dirty = True
        return name

    def _add_result_fields(self, names) -> None:
        """Allocate the output fields `names` of a feature (those that are there stay)."""
        for field in names:
            if field not in self.fields:
                self.fields[field] = self.xp.zeros(self.grid_shape, dtype=DTYPE)
                self._pml_copies += edge_extension_views_3d(self.fields[field], self.window)

    def geiger_report(self) -> dict:
        """GEIGER_SCALARS values and the dark counts by origin (dark_<origin>) of the last solve, the unfolded
        structure's [1/s; planar 2D 1/(s m)]; detection_probability nan without light, breakdown_voltage only with
        a terminal."""
        self._require_solve(self.geiger_name)
        report = self.system.geiger.report
        factor = touch_factor(self.mirror_faces, self.mirror_faces) if self.mirror_faces else 1.0
        dark = {f'dark_{origin}': factor * rate for origin, rate in report.dark.items()}
        light = factor * report.light
        reference = factor * report.absorbed if self.photon_rate is None else self.photon_rate
        values = {'ionization_integral': report.ionization_integral, 'trigger_probability': float(np.max(report.pair)),
                  'dark_count_rate': sum(dark.values()), 'light_count_rate': light,
                  'detection_probability': light / reference if reference > 0.0 else math.nan, **dark}
        if self.system.geiger.terminal is not None:
            values['breakdown_voltage'] = self.system.geiger.breakdown_voltage()
        return values

    def set_thermionic_emission(self, mask, richardson_n, richardson_p) -> None:
        """Thermionic emission (Richardson constants A*_n, A*_p [A/(m^2 K^2)]) instead of the SG face term across the
        heterointerface faces between free cells under mask; tensor meshes, band_model band_edges."""
        self.system.set_thermionic_emission(self._host_window_mask(mask, 'thermionic_emission').ravel(),
                                            richardson_n, richardson_p)
        self._dirty = True

    def set_band_to_band_tunneling(self, mask, prefactor, field, power) -> None:
        """Hurkx band-to-band tunnelling R = A D (E / 1 V/m)^P exp(-B / E) on the faces between free cells under mask;
        tensor meshes."""
        self.system.set_band_to_band_tunneling(self._host_window_mask(mask, 'band_to_band_tunneling').ravel(),
                                               prefactor, field, power)
        self._dirty = True

    def set_surface_mobility(self, mask, electron, hole) -> None:
        """Lombardi surface mobility (electron / hole (B, C, lambda, delta), SI) on the faces of the selection, normal
        field lagged by a re-solve loop."""
        self.system.set_surface_mobility(self._host_window_mask(mask, 'surface_mobility').ravel(), electron, hole)
        self._dirty = True

    def set_trap_assisted_tunneling(self, mask, electron_mass, hole_mass) -> None:
        """Hurkx trap-assisted tunnelling (SRH lifetimes / (1 + Gamma(E)), tunnelling masses m* / m_0) on the free
        cells under mask; tensor meshes."""
        self.system.set_trap_assisted_tunneling(self._host_window_mask(mask, 'trap_assisted_tunneling').ravel(),
                                                electron_mass, hole_mass)
        self._dirty = True

    def add_generation(self, mask, rate, waveform=None, ac_factor=0.0) -> None:
        """Add an applied generation rate [1/(m^3 s)] (scalar or full-grid array; 3D also an (nx, ny, 1) layer or a
        BoxValues) to generation_ext under mask; waveform (transient.Waveform of a factor [1]): the rate x its value at
        the solve time (quasi_static) or at every transient stage; ac_factor [1]: ac_factor x rate is modulated in a
        frequency_response study."""
        mask_window = self._device_window_mask(mask)
        rate_window = self._device_window_values(rate, 'generation rate')
        masked = self.xp.where(mask_window, rate_window, DTYPE(0.0))
        ac_factor = _finite_float(ac_factor, 'generation ac_factor', '1')
        if ac_factor:
            if self._generation_ac is None:
                self._generation_ac = np.zeros(self.window_shape)
            self._generation_ac += ac_factor * np.asarray(to_host(masked), dtype=np.float64)
        if waveform is None or not waveform.varies:
            factor = 1.0 if waveform is None else waveform(0.0)
            self.fields['generation_ext'][self.window] += masked * DTYPE(factor)
        else:
            if self._generation_static is not None:
                raise RuntimeError(f"drift_diffusion '{self.name}': a generation waveform is added after the first "
                                   'solve')
            values = np.broadcast_to(np.asarray(to_host(masked), dtype=np.float64), self.window_shape).copy()
            self._generation_waveforms.append([values, waveform])
        self._dirty = True

    def add_ohmic_contact(self, name, mask, voltage, ac_voltage=0.0, waveform=None, circuit=False, velocity_n=None,
                          velocity_p=None) -> ContactRegion:
        """Hold the semiconductor cells under mask at neutral equilibrium shifted by `voltage` [V]; ac_voltage [V]: its
        small-signal drive amplitude in a frequency_response study (phase 0); waveform: a transient.Waveform of the
        voltage in time (its base is the voltage; `voltage` then unused); circuit: the external circuit sets the voltage
        (the other three unused); velocity_n, velocity_p: surface recombination velocities [m/s] of the contact (None:
        unlimited)."""
        waveform = self._terminal_waveform(name, ac_voltage, waveform, circuit)
        start = 0.0 if circuit else waveform(self.time) if waveform is not None else voltage
        index = self.system.add_contact(name, self._host_window_mask(mask, 'ohmic contact').ravel(), start)
        region = ContactRegion(name, index)
        self.contacts.append(region)
        self.contact_ac_voltages.append(_finite_float(ac_voltage, f"ohmic_contact '{name}' ac_voltage"))
        self.contact_waveforms.append(waveform)
        self.set_contact_recombination(region, velocity_n, velocity_p)
        return region

    def set_contact_recombination(self, region: ContactRegion, velocity_n, velocity_p) -> None:
        """Surface recombination velocities S_n, S_p [m/s] of an ohmic contact (None: unlimited): J = q S (n - n_eq) out
        of the semiconductor; the next solve continues from the last converged state."""
        self.system.set_contact_recombination(region.index, velocity_n, velocity_p)
        self._dirty = True

    def add_schottky_contact(self, name, mask, voltage, barrier_height, richardson_n, richardson_p,
                             image_force_lowering=False, tunneling_mass=None, tunneling_length=3e-8,
                             ac_voltage=0.0, waveform=None, circuit=False, image_permittivity=None,
                             field_emission_mass_n=None, field_emission_mass_p=None) -> ContactRegion:
        """A Schottky contact on the semiconductor cells under mask: held at the metal equilibrium of the barrier
        height [eV] shifted by `voltage` [V], thermionic emission (Richardson constants [A/(m^2 K^2)]) on its faces to
        free cells, optional image-force lowering (image_permittivity, None: the static one), Fowler-Nordheim field
        emission (field_emission_mass_n / _p m* / m_0, None = off) and thermionic-field emission (tunneling_mass, None =
        off; path tunneling_length [m]); a ContactRegion like an ohmic contact (currents, voltage follow-up, AC drive,
        transient waveform, circuit)."""
        region = self.add_ohmic_contact(name, mask, voltage, ac_voltage, waveform, circuit)
        self.system.set_schottky(region.index, barrier_height, richardson_n, richardson_p, image_force_lowering,
                                 tunneling_mass, tunneling_length, image_permittivity, field_emission_mass_n,
                                 field_emission_mass_p)
        return region

    def set_nonlocal_tunneling(self, mask, axis, reduced_mass, prefactor_scale=1.0, max_length=2e-8) -> None:
        """Non-local (WKB two-band) band-to-band tunnelling from the free cells under mask along grid axis 'x' / 'y' /
        'z' (reduced mass m_r / m_0, prefactor scale, path length max_length [m]); lagged. ValueError when the axis is
        normal to a model mirror plane the selection reaches (a path would miss its image)."""
        axis_index = 'xyz'.index(axis) if isinstance(axis, str) else int(axis)
        if axis_index >= self.dimensions:
            raise ValueError(f"drift_diffusion '{self.name}': nonlocal_band_to_band_tunneling axis {axis!r} is not an "
                             f'axis of this {self.dimensions}D model')
        mask_window = self._host_window_mask(mask, 'nonlocal_band_to_band_tunneling')
        normal = {face for face in self._touched_faces(mask_window.ravel()) if face[0] == 'xyz'[axis_index]}
        if normal:
            raise ValueError(f"drift_diffusion '{self.name}': nonlocal_band_to_band_tunneling along "
                             f"{'xyz'[axis_index]} reaches the mirror plane(s) {', '.join(sorted(normal))}: a path "
                             'would end there instead of continuing into the image; draw the whole device along the '
                             'tunnelling axis')
        self.system.set_nonlocal_tunneling(mask_window.ravel(), axis_index, reduced_mass, prefactor_scale, max_length)
        self._dirty = True

    def set_light_emission(self, name, mask, mode, wavelength, *, gaussian=None, intensity=None, light_axis='z',
                           travelling=False, **options) -> str:
        """The active region of the device (light_emission.LightEmission: mode, wavelength [m] and its keyword options;
        one per physics) on the free semiconductor cells under mask; returns the name. Profile of the guided mode of an
        amplifier or laser: gaussian (centre, e^-2 half-widths of the intensity [m], both per axis of the model; a width
        None: uniform along that axis over the window), intensity (scalar or full-grid array >= 0 in any unit,
        normalised over the window and its mirror images; a resonance in 3D or (r, z): index^2 |E|^2), neither: uniform
        over the active region (needs the option confinement). 3D: light_axis = the axis from facet to facet, the
        device is as long as the window along it (option length unused); travelling: two waves along it whose powers
        change from plane to plane (travelling_light.TravellingLight; intensity is then normalised per plane).
        Axisymmetric: a laser with a quality_factor only. ValueError for what a mesh or geometry cannot hold."""
        label = f"drift_diffusion '{self.name}': light_emission '{name}'"
        if not self.system.supports_light_emission:
            raise ValueError(f'{label} works on tensor meshes only')
        if self.system.light is not None:
            raise ValueError(f'{label}: a device has one light_emission feature (several domains can be selected)')
        active = self._host_window_mask(mask, 'light_emission').ravel()
        if travelling and self.dimensions != 3:
            raise ValueError(f'{label}: light that changes along the device needs a 3D model; in a 2D cross-section it '
                             'has one power along z')
        light = (TravellingLight if travelling else LightEmission)(label, mode, active, wavelength, **options)
        if light.guided and self.axisymmetric and light.quality_factor is None:
            raise ValueError(f'{label}: a guided mode travels along z, normal to a planar 2D cross-section, or along '
                             "an axis of a 3D model; an axisymmetric model takes mode 'led' or a laser with a "
                             'quality_factor')
        if light_axis not in ('x', 'y', 'z'):
            raise ValueError(f"{label}: light_axis must be 'x', 'y' or 'z', got {light_axis!r}")
        self._light_axis = 'xyz'.index(light_axis)
        if gaussian is not None and intensity is not None:
            raise ValueError(f'{label}: give a gaussian or an intensity profile, not both')
        if self.current_unit == 'A':   # cell volumes hold the whole device
            light.depth = 1.0
        if gaussian is not None:
            centre, widths = gaussian
            if not len(centre) == len(widths) == self.dimensions:
                raise ValueError(f'{label}: a gaussian needs a centre and a half-width (or None) for each of the '
                                 f'{self.dimensions} axes of the model')
            if travelling and widths[self._light_axis] is not None:
                raise ValueError(f'{label}: light that travels along {light_axis} has no half-width along it')
            for axis, value, width in zip('xyz', centre, widths):
                if width is not None and not (math.isfinite(width) and width > 0.0 and value is not None
                                              and math.isfinite(value)):
                    raise ValueError(f'{label}: the mode needs a half-width > 0 m and a centre along {axis}, got '
                                     f'{width}, {value}')
        elif intensity is not None:
            intensity = np.broadcast_to(self._host_window_values(intensity), self.window_shape).ravel().copy()
            if not (np.all(np.isfinite(intensity)) and np.all(intensity >= 0.0) and np.any(intensity > 0.0)):
                raise ValueError(f'{label}: the mode intensity must be finite and >= 0, and > 0 somewhere')
        self.system.light = light
        self.light_name = name
        self._light_profile = (gaussian, intensity)
        self._dirty = True
        return name

    def set_quantum_well(self, name, mask, growth_axis, wells, recipe, barrier_affinity=None) -> str:
        """The semiconductor cells under mask are `wells` equal quantum wells (quantum_well_layer.WellRecipe at this
        temperature, mirror images counted) stacked along growth_axis 'x' / 'y' / 'z': their band data replace the
        material's, a light_emission in them takes their emission and gain. barrier_affinity [eV]: None, that of the
        cells beside them. One per physics; returns the name."""
        label = f"drift_diffusion '{self.name}': quantum_well '{name}'"
        if not self.system.supports_light_emission:
            raise ValueError(f'{label} works on tensor meshes only')
        if self.system.well is not None:
            raise ValueError(f'{label}: a device has one quantum_well feature (several domains can be selected)')
        axis = 'xyz'.find(growth_axis)
        if not 0 <= axis < self.dimensions or (self.axisymmetric and axis == 0):
            raise ValueError(f'{label}: growth_axis {growth_axis!r} is not an axis flat layers can be stacked along in '
                             f"this {'axisymmetric' if self.axisymmetric else f'{self.dimensions}D'} model")
        if not math.isclose(recipe.well.temperature, self.temperature, rel_tol=1e-9):
            raise ValueError(f'{label}: the wells are described at {recipe.well.temperature:g} K, the device is at '
                             f'{self.temperature:g} K')
        self.system.well = QuantumWellLayer(label, self._host_window_mask(mask, 'quantum_well').ravel(), axis, wells,
                                            recipe, barrier_affinity)
        self.well_name = name
        self._dirty = True
        return name

    def _place_wells(self) -> None:
        """Mirror planes across the wells for the next preparation; ValueError for a light that asks for wells and has
        none."""
        well, light = self.system.well, self.system.light
        if well is not None:
            well.mirrors = tuple(f"{'xyz'[well.axis]}_{side}" in self.mirror_faces for side in ('lo', 'hi'))
        elif light is not None and isinstance(light.gain, WellLaw):
            raise ValueError(f"{light.label}: gain_model 'quantum_well' needs a quantum_well feature on the same "
                             'domains')

    def _check_wells(self) -> None:
        """Subbands, tables and layer share at the build, so that wells the model cannot hold fail there and not after
        other physics have run (a material that follows a state may have no values yet: then at the first solve)."""
        self._place_wells()
        if self.system.well is None:
            return
        materials = self._host_materials()
        semiconductor = materials['n_intrinsic'] > 0.0
        if all(name in materials and np.all(materials[name][semiconductor] > 0.0)
               for name in ('band_gap', 'dos_conduction', 'dos_valence')) and self.lattice_temperature is None:
            self.system.vt = self.thermal_voltage
            self.system._set_bands(materials, semiconductor)

    def well_report(self) -> dict:
        """QuantumWellLayer.report and, after a solve, its solution (density and gain in the wells)."""
        system = self.system
        self._require_solve(self.well_name)
        return {**system.well.report(), **system.well.solution(system, system._state)}

    def well_subbands(self) -> dict:
        """quantum_well_layer.subbands of the wells."""
        return subbands(self._require_wells().recipe)

    def well_spectra(self, injected, wavelengths=None, points=201):
        """quantum_well.GainMap of the wells at their doping: injected densities [1/m^3] (per volume of the wells) and
        a wavelength range (quantum_well_layer.spectra)."""
        well = self._require_wells()
        gains, _ = spectra(well.recipe, well.doping, tuple(float(value) for value in injected), wavelengths, points)
        return gains

    def _require_wells(self):
        well = self.system.well
        if well is None or well.tables is None:
            raise ValueError(f"drift_diffusion '{self.name}': no quantum_well feature with prepared wells")
        return well

    def set_light_power(self, power) -> None:
        """New guided power [W] of an amplifier (a reused sweep build); the next solve ramps to it."""
        self.system.light.set_power(float(power))
        self._dirty = True

    def _prepare_light(self) -> None:
        """Mirror images and mode profile of the light emission for the next set_inputs."""
        light = self.system.light
        if light is None:
            return
        faces = self.mirror_faces
        light.multiplicity = touch_factor(faces, faces) if faces else 1.0
        window_edges = [np.asarray(edges, dtype=np.float64)[window.start:window.stop + 1]
                        for edges, window in zip(self.domain.cell_edges(), self.window)]
        axis_images = [2.0 ** sum(face[0] == axis for face in faces) for axis in 'xyz'[:len(window_edges)]]
        volumes = self.current_unit == 'A'
        if light.guided and volumes:
            axis = self._light_axis if self.dimensions == 3 else 1   # (r, z): the rotation axis
            widths = np.diff(window_edges[axis])
            if light.travelling:
                along = [1] * self.dimensions
                along[axis] = -1
                plane = np.broadcast_to(np.arange(widths.size).reshape(along), self.window_shape).ravel()
                light.set_planes(plane, widths, tuple(f"{'xyz'[axis]}_{side}" in faces for side in ('lo', 'hi')))
            else:
                facets = light.reflectivities
                if axis_images[axis] > 1.0 and facets is not None and (axis_images[axis] > 2.0
                                                                       or facets[0] != facets[1]):
                    raise ValueError(f'{light.label}: a mirror plane across the light path needs a device that is the '
                                     'same from both ends: one mirror plane and two equal reflectivities')
                light.set_volumes(axis_images[axis] * float(np.sum(widths)))
        gaussian, intensity = self._light_profile
        if gaussian is not None:
            parts = [mode_axis(edges, centre, width, images)
                     for centre, width, edges, images in zip(*gaussian, window_edges, axis_images)]
            profile = parts[0]
            for part in parts[1:]:
                profile = np.multiply.outer(profile, part)
            profile = profile.ravel()
            if volumes and self.axisymmetric:   # normalised over the rings of the window
                profile = profile / (light.multiplicity * float(profile @ self.system.cell_area))
            light.intensity = light.span * profile if volumes else profile
        elif intensity is not None:
            if light.travelling:   # integral 1 over every plane (its images across the light included)
                section = self.system.cell_area / widths[plane]
                total = light.multiplicity / light.lengthwise * np.bincount(plane, intensity * section, widths.size)
                if not np.all(total > 0.0):
                    raise ValueError(f'{light.label}: the mode intensity is 0 in a whole plane of cells across the '
                                     'light axis: light that travels along the device needs a mode in every plane')
                light.intensity = intensity / total[plane]
            else:
                light.intensity = (intensity * light.span
                                   / (light.multiplicity * float(intensity @ self.system.cell_area)))

    def light_report(self) -> dict:
        """LightEmission.report of the last solve (the whole device, mirror images included; powers and rates over its
        length) + injected_current [A] (the sum of the currents that flow in through the contacts), voltage [V] (their
        largest difference), internal_quantum_efficiency = q (spontaneous + stimulated rate) / injected current and
        wall_plug_efficiency = output power (an amplifier with an input: the added power) / sum(I V), both 0 without a
        current."""
        self._require_solve(self.light_name)
        system, light = self.system, self.system.light
        values = light.report(system, system._state)
        currents = [sum(self.contact_currents(region)) for region in self.contacts]
        error = max((self.contact_current_error(region) for region in self.contacts), default=0.0)
        injected = sum(current for current in currents if current > 0.0)
        flows = error < UNRESOLVED * injected   # else no ratio to a current that is numerical error
        photons = ELEMENTARY_CHARGE * (values['spontaneous_rate'] + values['stimulated_rate'])
        voltages = [self.contact_voltage(region) for region in self.contacts]
        delivered = light.depth * sum(current * voltage for current, voltage in zip(currents, voltages))
        output = values['added_power'] if 'input_power' in values else values.get('output_power', 0.0)
        values.update(injected_current=light.depth * injected, voltage=max(voltages) - min(voltages),
                      internal_quantum_efficiency=photons / (light.depth * injected) if flows else 0.0,
                      wall_plug_efficiency=output / delivered if flows and delivered > 0.0 else 0.0)
        return values

    def light_along(self) -> dict:
        """TravellingLight.along of the last solve + position [m]: the centres of the planes along the light axis (the
        drawn device), light_axis its name."""
        self._require_solve(self.light_name)
        light = self.system.light
        if light is None or not light.travelling:
            raise ValueError(f"drift_diffusion '{self.name}': no light_emission with longitudinal 'travelling'")
        window = self.window[self._light_axis]
        centres = np.asarray(self.domain.cell_centers()[self._light_axis], dtype=np.float64)[window]
        return {'position': centres, 'light_axis': 'xyz'[self._light_axis], **light.along(self.system._state)}

    @property
    def runtime_warnings(self) -> list:
        """Append-only run warnings of the system (thermionic-field emission cut off at the Fermi level, a
        coarse mesh for the density-gradient correction); the studies log new entries."""
        return self.system.runtime_warnings

    def add_gate(self, name, mask, voltage, work_function_difference=0.0, ac_voltage=0.0, waveform=None,
                 circuit=False) -> GateRegion:
        """Hold psi = voltage - work_function_difference [V] on the insulating cells under mask; ac_voltage, waveform
        and circuit as for a contact."""
        waveform = self._terminal_waveform(name, ac_voltage, waveform, circuit)
        start = 0.0 if circuit else waveform(self.time) if waveform is not None else voltage
        index = self.system.add_gate(name, self._host_window_mask(mask, 'gate').ravel(), start,
                                     work_function_difference)
        region = GateRegion(name, index)
        self.gates.append(region)
        self.gate_ac_voltages.append(_finite_float(ac_voltage, f"gate '{name}' ac_voltage"))
        self.gate_waveforms.append(waveform)
        self._dirty = True
        return region

    def add_probe(self, site, component) -> SiteProbe:
        """transient_probe of PROBE_COMPONENTS `component` at system site `site` (tensor: probe_site of a cell;
        triangles: node_site of a mesh node)."""
        if component not in PROBE_COMPONENTS:
            raise ValueError(f"drift_diffusion '{self.name}': probe component must be one of "
                             f'{tuple(PROBE_COMPONENTS)}, got {component!r}')
        if not 0 <= int(site) < self.system.n_cells:
            raise ValueError(f"drift_diffusion '{self.name}': probe site {site} is outside the solved window")
        probe = SiteProbe(int(site), component, [], [])
        self.probes.append(probe)
        return probe

    def probe_site(self, cell) -> int:
        """Flat window site of a full-grid cell (ix, iy[, iz]) (ValueError outside the window)."""
        local = [int(index) - window.start for index, window in zip(cell, self.window)]
        if len(local) != len(self.window_shape) or any(not 0 <= index < count
                                                       for index, count in zip(local, self.window_shape)):
            raise ValueError(f"drift_diffusion '{self.name}': probe cell {tuple(cell)} is outside the window")
        return int(np.ravel_multi_index(tuple(local), self.window_shape))

    def _record_probes(self, t, replace_same_time=False) -> None:
        """Append every probe's value of the last state at time t (replace_same_time: overwrite a sample at t)."""
        state = self.system._state
        if not self.probes or state is None:
            return
        for probe in self.probes:
            scaled = state[probe.site, 'VNP'.index(probe.component)]
            value = float(scaled * (self.system.vt if probe.component == 'V' else self.system.scale))
            if replace_same_time and probe.times and probe.times[-1] == t:
                probe.values[-1] = value
            else:
                probe.times.append(float(t))
                probe.values.append(value)

    # --- external circuit (circuit_drive.CircuitDrive on the system) --------------------------------------------

    def _terminal_waveform(self, name, ac_voltage, waveform, circuit):
        """The waveform of a new contact or gate (None: constant); a circuit-driven one joins _circuit_terminals and
        takes neither a waveform nor an ac_voltage (ValueError)."""
        waveform = waveform if waveform is not None and waveform.varies else None
        if circuit:
            if waveform is not None or ac_voltage != 0.0:
                raise ValueError(f"drift_diffusion '{self.name}': '{name}' has drive 'circuit': its voltage comes from "
                                 'the netlist, not from a waveform or an ac_voltage')
            self._circuit_terminals.append(name)
        return waveform

    def _connect_circuit(self) -> None:
        """The system's CircuitDrive between the external circuit and the contacts / gates it drives (finalize: every
        feature is applied); ValueError when they do not match one to one or a planar 2D device has no thickness."""
        names = self._circuit_terminals
        if self.circuit is None:
            if names:
                raise ValueError(f"drift_diffusion '{self.name}': {', '.join(names)}: drive 'circuit' needs an "
                                 'external_circuit')
            return
        circuit = self.circuit
        missing = sorted(circuit.device_names - set(names))
        extra = sorted(set(names) - circuit.device_names)
        if missing or extra or not names or len(circuit.system.port_names) != len(names):
            raise ValueError(f"drift_diffusion '{self.name}': the X elements of {circuit.label} and the contacts / "
                             f"gates with drive 'circuit' must match one to one (X elements without one: "
                             f"{', '.join(missing) or '-'}; without an X element: {', '.join(extra) or '-'})")
        if self.current_unit != 'A' and self.thickness is None:
            raise ValueError(f"drift_diffusion '{self.name}': the external_circuit of a planar 2D device needs the "
                             'setting thickness (the depth that turns A/m into A)')
        system = self.system
        order = system.contact_names + system.gate_names
        system.circuit_drive = CircuitDrive(system, circuit, [order.index(name) for name in circuit.system.port_names])

    def _set_circuit_scale(self) -> None:
        """Amperes in the circuit per unit of the system's (drawn) terminal currents: the depth of a planar 2D device x
        the mirror_factor of the terminal's held sites (known after set_inputs). ValueError for a driven terminal that
        misses a mirror plane: its image is a second contact the netlist does not have."""
        system = self.system
        drive = system.circuit_drive
        if drive is None:
            return
        depth = 1.0 if self.current_unit == 'A' else self.thickness
        terminal = drive.terminal_sites()
        for k, port in enumerate(drive.ports):
            member = terminal == port
            missed = self.mirror_faces and set(self.mirror_faces) - self._touched_faces(member)
            if missed:
                name = drive.circuit.system.port_names[k]
                raise ValueError(f"drift_diffusion '{self.name}': the circuit-driven '{name}' does not reach the "
                                 f"mirror plane {', '.join(sorted(missed))}: the mirror image is a second contact that "
                                 'the netlist does not name; model the whole device')
            drive.scale[k] = depth * self.mirror_factor(member)

    # --- time-dependent inputs (waveforms) and the transient --------------------------------------------------

    def _voltages_at(self, t) -> np.ndarray:
        """Contact then gate voltages [V] at time t (waveforms; the fixed voltages otherwise)."""
        system = self.system
        contacts = [waveform(t) if waveform is not None else voltage
                    for waveform, voltage in zip(self.contact_waveforms, system.contact_voltages)]
        gates = [waveform(t) if waveform is not None else voltage
                 for waveform, voltage in zip(self.gate_waveforms, system.gate_voltages)]
        return np.array(contacts + gates, dtype=np.float64)

    def _set_held_voltages(self, t) -> bool:
        """Write the waveform voltages at t into the system (results, the next stationary solve); True when one
        changed."""
        system, changed = self.system, False
        for values, waveforms in ((system.contact_voltages, self.contact_waveforms),
                                  (system.gate_voltages, self.gate_waveforms)):
            for index, waveform in enumerate(waveforms):
                if waveform is not None:
                    value = waveform(t)
                    changed = changed or value != values[index]
                    values[index] = value
        return changed

    def _apply_generation(self, t) -> bool:
        """generation_ext = the constant features + every generation waveform's rate x its value at t (written only
        when a value changed); True when it changed."""
        if not self._generation_waveforms:
            return False
        factors = tuple(waveform(t) for _, waveform in self._generation_waveforms)
        if factors == self._generation_factors:
            return False
        if self._generation_static is None:
            self._generation_static = np.array(to_host(self.fields['generation_ext'][self.window]), dtype=np.float64)
        total = self._generation_static.copy()
        for (values, _), factor in zip(self._generation_waveforms, factors):
            total += factor * values
        self.fields['generation_ext'][self.window] = self.xp.asarray(total, dtype=DTYPE)
        self._generation_factors = factors
        return True

    def _apply_waveforms(self, t) -> None:
        """Quasi-static inputs at t: waveform voltages and generation (a change marks the next step for a solve)."""
        voltages = self._set_held_voltages(t)
        generation = self._apply_generation(t)
        light = self._set_trap_light(t)
        if voltages or generation or light:
            self._dirty = True

    def _set_trap_light(self, t) -> bool:
        """The light factors of the bulk traps at t (the next solve ramps to them); True when one changed."""
        changed = False
        for feature, waveform in self._trap_waveforms:
            value = float(waveform(t))
            changed = changed or value != feature.light
            feature.light = value
        return changed

    def _before_stage(self, t) -> None:
        """TransientIntegrator.before_stage: the lattice temperature and the light on the traps of time t."""
        if self.temperature_laws:
            self._apply_ramp(t)
        if self._set_trap_light(t):
            self.system.apply_trap_light()

    def _solve_start(self) -> None:
        """The stationary state a transient starts from; bulk traps with a given initial filling hold it there, catch
        and release nothing, and are set free by the first step."""
        system = self.system
        system.hold_trap_filling = any(feature.values.get('filling') is not None
                                       for feature in system.bulk_trap_features)
        if system.hold_trap_filling:   # another charge: no continuation from an earlier run
            system.forget_converged_state()
        try:
            self._solve()
        finally:
            system.hold_trap_filling = False

    def _transient_inputs(self, t):
        """(voltages [V], physical generation per site [1/(m^3 s)]) at t (TransientIntegrator.inputs)."""
        constant, parts = self._site_generation
        generation = constant.copy()
        for (_, waveform), values in zip(self._generation_waveforms, parts):
            generation += waveform(t) * values
        return self._voltages_at(t), generation

    def _prepare_transient_inputs(self) -> None:
        """Per-site generation of the set inputs (system.site_generation): the coupled slot + the constant features,
        and per waveform its rate."""
        coupled = self._coupled_generation()
        constant = (self._generation_static if self._generation_static is not None
                    else np.asarray(to_host(self.fields['generation_ext'][self.window]), dtype=np.float64))
        system = self.system
        self._site_generation = (system.site_generation((coupled + constant).ravel()),
                                 [system.site_generation(values.ravel()) for values, _ in self._generation_waveforms])

    def _transient_breakpoints(self) -> tuple:
        waveforms = [waveform for waveform in self.contact_waveforms + self.gate_waveforms if waveform is not None]
        waveforms += [waveform for _, waveform in self._generation_waveforms + self._trap_waveforms]
        return tuple(point for waveform in waveforms for point in waveform.breakpoints())

    def solve_start(self, t) -> None:
        """transient: the stationary state at t, from which the integrator starts, without the light that a coupling
        brings during the steps (driven_slots)."""
        if not self.transient or (self.integrator is not None and self.n_solves):
            return
        system, t_start = self.system, float(t)
        if not self._finalized:
            self.finalize()
        if len(self._heat_readers) > 1:
            raise RuntimeError(f"drift_diffusion '{self.name}': the heat of a transient goes to one "
                               'semiconductor_heat_dissipation coupling (each transfer takes the energy since the '
                               'last one)')
        self.integrator = None
        self._forget_ramp()
        if system.circuit_drive is not None:
            system.circuit_drive.time = float(t_start)   # the sources' values there, as the waveforms
        self._apply_waveforms(t_start)
        self.time = t_start
        self._starts_dark = GENERATION_SLOT in self.driven_slots
        try:
            self._solve_start()
            self._prepare_transient_inputs()
        finally:
            lit, self._starts_dark = self._starts_dark and bool(self.xp.any(self.fields[GENERATION_SLOT])), False
        self.integrator = TransientIntegrator(
            system, self._transient_inputs, self.time_scheme, self.time_tolerance, self.absolute_density,
            self.initial_time_step, self.time_step, self._transient_breakpoints())
        self.integrator.on_step = self._after_transient_step
        if self.temperature_laws or self._trap_waveforms:
            self.integrator.before_stage = self._before_stage
        if self.temperature_laws and system.site_temperature is not None:
            system.held_scale = system.scale
        self._temperature_time = self._heat_start = self._heat_time = t_start
        self._heat_energy = self._heat_power = None
        self.integrator.start(t_start)
        self._dirty = lit   # the first step takes the light that arrived already, as an input change
        self._start_recorded = False

    def _advance_transient(self, t_start, t_end) -> None:
        """One runner step of the transient: the stationary state at t_start on the first call (or after
        reset_records); after an input change outside the waveforms (materials, the coupled generation, a feature
        value) the inputs are re-read and the history restarts from the current state; then
        TransientIntegrator.advance(t_end) and the outputs."""
        system = self.system
        self._advance_end = t_end
        if self.integrator is None or self.n_solves == 0:
            self.solve_start(t_start)
        if not self._start_recorded:
            self._start_recorded = True
            self._record_probes(t_start)
        if self._dirty:
            start = time.perf_counter()
            self._set_system_inputs()
            converged = system.converged_state()
            system._state = system._scaled_state(converged['psi'], converged['n'], converged['p'])
            self._prepare_transient_inputs()
            self.integrator.restart(t_start)
            self._solve_seconds += time.perf_counter() - start
        start = time.perf_counter()
        self.integrator.advance(t_end)
        self.time = t_end
        self._set_held_voltages(t_end)
        self._apply_generation(t_end)
        self._write_outputs()
        self.n_solves += 1
        self._dirty = False
        self._solve_seconds += time.perf_counter() - start

    def _after_transient_step(self, t) -> None:
        """After each accepted step: the probes, and with a self-heating coupling the heat of the step added to the
        energy since the last transfer: trapezoid of the powers at its ends, the power at its end for the first step
        after a (re)start (its start is before an input jump)."""
        self._record_probes(t)
        if self.on_accepted_step is not None and t < self._advance_end:
            self.on_accepted_step(t)
        if not self._heat_readers:
            return
        power = self._transient_heat(*self._heat_readers[0])
        mean = power
        if self._heat_power is not None and len(self.integrator.history) > 2:
            mean = 0.5 * (self._heat_power + power)
        energy = (t - self._heat_time) * mean
        self._heat_energy = energy if self._heat_energy is None else self._heat_energy + energy
        self._heat_power, self._heat_time = power, t

    def _transient_heat(self, radiative_escape, peltier):
        """Heat [W/m; W] per site of the last accepted step: system.heat_power, with peltier also the reversible heat of
        the carriers that accumulate (system.storage_heat)."""
        heat, _ = self.system.heat_power(radiative_escape, peltier)
        return heat + self.system.storage_heat(self.integrator.history[-1].rate) if peltier else heat

    def _transient_power(self) -> tuple:
        """(conduction, conduction + displacement) power sum(I V) of the contacts (and the gates) into the device at the
        last accepted step [W/m; W], drawn half."""
        record, contacts = self.integrator.record, len(self.system.contact_names)
        voltages = self.system._converged['voltages']
        currents = record.contacts[-1]
        conduction = float(np.dot(currents[:, 0] + currents[:, 1], voltages[:contacts]))
        displacement = (float(np.dot(currents[:, 2], voltages[:contacts]))
                        + float(np.dot(record.gates[-1], voltages[contacts:])))
        return conduction, conduction + displacement

    def transient_terminal(self, name):
        """(times [s], total, conduction, displacement, electron, hole currents [current_unit] into the device through
        contact / gate `name`, largest Kirchhoff residual) of the accepted transient steps, x the terminal's
        mirror_factor; ValueError before a transient step."""
        if self.integrator is None or not self.integrator.record.times:
            raise ValueError(f"drift_diffusion '{self.name}': no transient step was run (time_stepping 'transient' in "
                             'a time_dependent study)')
        kind, region, _ = self.small_signal_terminal(name)
        system, record = self.system, self.integrator.record
        times = np.array(record.times, dtype=np.float64)
        if kind == 'contact':
            factor = self.mirror_factor(system.contact_cells & (system.contact_index == region.index))
            values = np.array([row[region.index] for row in record.contacts], dtype=np.float64) * factor
            electron, hole, displacement = values[:, 0], values[:, 1], values[:, 2]
        else:
            factor = self.mirror_factor(system.gate_cells & (system.gate_index == region.index))
            displacement = np.array([row[region.index] for row in record.gates], dtype=np.float64) * factor
            electron = hole = np.zeros_like(displacement)
        conduction = electron + hole
        residual = record.kirchhoff()
        if residual > UNRESOLVED and not any(LOST_CURRENT in text for text in system.runtime_warnings):
            system.runtime_warnings.append(f"drift_diffusion '{self.name}': {LOST_CURRENT}: in the worst step {residual:.2g} "
                                           'of the largest terminal current of the run; a smaller tolerance helps')
        return times, conduction + displacement, conduction, displacement, electron, hole, residual

    # --- small-signal AC (frequency_response study: solver_hooks.FrequencyResponseSolver) ---------------------------

    def reset_frequency_response(self) -> None:
        """Converge the DC state (when an input changed or before the first solve), free the kept Newton factor and
        linearise the state (small_signal.SmallSignalAnalysis: ValueError without a drive: ac_voltage, modulated
        generation or an AC source of the circuit, unless noise is requested); clears the solved frequencies."""
        if self.system.circuit_drive is not None:
            self.system.circuit_drive.time = None
        if self._dirty or self.n_solves == 0:
            self._solve()
        self.release_small_signal()
        self.small_signal_points = []
        self.system.release_kept_factors()   # the complex factor replaces the real Newton one
        start = time.perf_counter()
        self.small_signal = SmallSignalAnalysis(self.system, self.contact_ac_voltages, self.gate_ac_voltages,
                                                generation_ac=self._site_generation_ac(),
                                                circuit_drive=self.system.circuit_drive,
                                                noise_terminals=self._noise_indices())
        self._small_signal_seconds += time.perf_counter() - start

    def request_noise(self, name) -> None:
        """Solve the noise of the current into the contact or gate `name` at every small-signal frequency (noise.py)."""
        if name not in self.noise_terminals:
            self.noise_terminals.append(name)

    def _noise_indices(self) -> tuple:
        """Terminal indices (contacts, then gates) of noise_terminals; ValueError for a terminal that misses a mirror
        plane of the model (the halves share its current: it is not the sum of independent ones)."""
        names = self.system.contact_names + self.system.gate_names
        for name in self.noise_terminals:
            missed = set(self.mirror_faces) - self._touched_faces(self.terminal_member(name))
            if missed:
                raise ValueError(f"drift_diffusion '{self.name}': the noise of '{name}' needs the whole device: the "
                                 f"terminal does not reach the mirror plane {', '.join(sorted(missed))}, so it has a "
                                 'separate image terminal')
        return tuple(names.index(name) for name in self.noise_terminals)

    def terminal_member(self, name):
        """Held sites (bool) of the contact or gate `name`."""
        kind, region, _ = self.small_signal_terminal(name)
        system = self.system
        return (system.contact_cells & (system.contact_index == region.index) if kind == 'contact'
                else system.gate_cells & (system.gate_index == region.index))

    def _site_generation_ac(self):
        """Modulated pair generation per site [1/(m^3 s)]: ac_generation_factor x the coupled slot + ac_factor x the
        rate of each generation feature; None without any."""
        modulation = self._generation_ac
        if self.ac_generation_factor:
            coupled = self.ac_generation_factor * np.asarray(to_host(self.fields['generation'][self.window]),
                                                             dtype=np.float64)
            modulation = coupled if modulation is None else modulation + coupled
        return None if modulation is None else self.system.site_generation(np.asarray(modulation).ravel())

    def solve_frequency_response(self, frequency) -> None:
        """One complex solve of (J + j omega M) x = b at `frequency` [Hz]; its terminal currents join
        small_signal_points."""
        if self.small_signal is None:
            raise RuntimeError(f"drift_diffusion '{self.name}': reset_frequency_response before "
                               'solve_frequency_response')
        start = time.perf_counter()
        self.small_signal_points.append(self.small_signal.solve(float(frequency)))
        self._small_signal_seconds += time.perf_counter() - start

    def release_small_signal(self) -> None:
        """Free the small-signal analysis (its complex factor; a DC re-solve does: its state is gone). The solved
        frequencies stay (the admittance result reads them after the study)."""
        if self.small_signal is not None:
            self.small_signal.release()
            self.small_signal = None

    def small_signal_terminal(self, name):
        """(kind 'contact' / 'gate', region, AC drive [V]) of the contact or gate feature `name`; ValueError otherwise."""
        for region, drive in zip(self.contacts, self.contact_ac_voltages):
            if region.name == name:
                return 'contact', region, drive
        for region, drive in zip(self.gates, self.gate_ac_voltages):
            if region.name == name:
                return 'gate', region, drive
        names = ', '.join(region.name for region in self.contacts + self.gates) or 'none'
        raise ValueError(f"drift_diffusion '{self.name}': no ohmic_contact or gate named '{name}' (terminals: "
                         f'{names})')

    def small_signal_admittance(self, terminal=''):
        """(frequencies [Hz] ascending, complex Y [S/m; S in (r, z)] = I_terminal / V_ac of the driven terminal,
        terminal name, drive name, Kirchhoff residual) over small_signal_points: I the AC current into the device
        through `terminal` (empty: the driven one), x its mirror_factor. ValueError unless exactly one contact / gate
        is driven (and nothing else: no modulated generation, no external circuit), or before a frequency_response
        solve. The residual is the largest over the frequencies of max(|sum of all terminal currents|, the error of the
        contact currents (terminal_currents)) / max |current| (drawn half)."""
        if self._site_generation_ac() is not None or self.circuit is not None:
            raise ValueError(f"drift_diffusion '{self.name}': an admittance is the current per volt of one ac_voltage; "
                             'with a modulated generation or an external_circuit use small_signal_response')
        drives = [region.name for region, drive in zip(self.contacts + self.gates,
                                                       self.contact_ac_voltages + self.gate_ac_voltages) if drive != 0]
        if len(drives) != 1:
            raise ValueError(f"drift_diffusion '{self.name}': an admittance needs exactly one driven terminal "
                             f"(ac_voltage != 0), got {', '.join(drives) or 'none'}")
        drive_name = drives[0]
        _, _, drive_voltage = self.small_signal_terminal(drive_name)
        name = terminal or drive_name
        kind, region, _ = self.small_signal_terminal(name)
        points = sorted(self.small_signal_points, key=lambda point: point.frequency)
        if not points:
            raise ValueError(f"drift_diffusion '{self.name}': no small-signal frequency was solved (a "
                             'frequency_response study fills the admittance)')
        factor = self.mirror_factor(self.terminal_member(name))
        frequencies = np.array([point.frequency for point in points], dtype=np.float64)
        currents = np.array([(point.contact_currents if kind == 'contact' else point.gate_currents)[region.index]
                             for point in points], dtype=np.complex128)
        residual = 0.0
        for point in points:
            terminal_currents = np.array(point.contact_currents + point.gate_currents, dtype=np.complex128)
            largest = float(np.max(np.abs(terminal_currents)))
            if largest > 0.0:
                residual = max(residual, abs(complex(np.sum(terminal_currents))) / largest, point.current_error / largest)
        return frequencies, currents * factor / drive_voltage, name, drive_name, residual

    def small_signal_response(self, quantity):
        """(frequencies [Hz] ascending, complex amplitudes, unit, label) over small_signal_points of `quantity`: the
        current into the device through the contact or gate of that name [current_unit, x its mirror_factor], else a
        node voltage V(a) / V(a, b) [V] or element current I(R1) [A] of the external circuit (core.circuit.
        circuit_quantity), or the light output [W] of the laser or LED named light_name. ValueError before a
        frequency_response solve or for an unknown quantity."""
        points = sorted(self.small_signal_points, key=lambda point: point.frequency)
        if not points:
            raise ValueError(f"drift_diffusion '{self.name}': no small-signal frequency was solved (a "
                             'frequency_response study fills the response)')
        frequencies = np.array([point.frequency for point in points], dtype=np.float64)
        system = self.system
        names = system.contact_names + system.gate_names
        if quantity in names:
            kind, region, _ = self.small_signal_terminal(quantity)
            values = [(point.contact_currents if kind == 'contact' else point.gate_currents)[region.index]
                      for point in points]
            factor = self.mirror_factor(self.terminal_member(quantity))
            return (frequencies, np.array(values, dtype=np.complex128) * factor, self.current_unit,
                    f'current of {quantity}')
        if self.light_name is not None and quantity == self.light_name:
            if system.light.mode == AMPLIFIER:
                raise ValueError(f"drift_diffusion '{self.name}': '{quantity}' is an amplifier at a fixed power: "
                                 'only a laser or an LED has a light output response')
            return (frequencies, np.array([point.output_power for point in points], dtype=np.complex128), 'W',
                    f'light output of {quantity}')
        if self.circuit is None:
            raise ValueError(f"drift_diffusion '{self.name}': '{quantity}' is no contact or gate ({', '.join(names)}) "
                             'and there is no external_circuit')
        circuit = self.circuit
        parsed = circuit_quantity(circuit.netlist, quantity, f"drift_diffusion '{self.name}'")
        values = np.zeros(frequencies.size, dtype=np.complex128)
        if parsed.kind == 'current':
            element = circuit.netlist.elements[parsed.element].name
            values[:] = [circuit.system.element_values(point.circuit)[element][1] for point in points]
        else:
            for node, sign in ((parsed.plus, 1.0), (parsed.minus, -1.0)):
                if node >= 0:
                    values += sign * np.array([point.circuit.x[node] for point in points])
        return frequencies, values, parsed.unit, parsed.text

    def set_contact_voltage(self, region: ContactRegion, voltage) -> None:
        """New applied voltage [V] of an ohmic contact (a reused sweep build; with a waveform: its numeric base, a
        RuntimeError for an expression of t); the next solve continues from the last converged state."""
        self.system.contact_voltages[region.index] = self._waveform_base(self.contact_waveforms[region.index],
                                                                         voltage, region.name)
        self._dirty = True

    def set_gate_voltage(self, region: GateRegion, voltage) -> None:
        """New applied voltage [V] of a gate (a reused sweep build; with a waveform as for a contact)."""
        self.system.gate_voltages[region.index] = self._waveform_base(self.gate_waveforms[region.index], voltage,
                                                                      region.name)
        self._dirty = True

    def _waveform_base(self, waveform, voltage, name) -> float:
        """The held voltage now after a sweep sets `voltage`: itself, or the waveform's value with it as base."""
        if waveform is None:
            return float(voltage)
        if callable(waveform.base):
            raise RuntimeError(f"drift_diffusion '{self.name}': '{name}' voltage is an expression of t; a sweep cannot "
                               'set it')
        waveform.base = float(voltage)
        return waveform(self.time)

    def contact_voltage(self, region: ContactRegion) -> float:
        """The contact's current applied voltage [V] (the feature value, or the last set_contact_voltage)."""
        return self.system.contact_voltages[region.index]

    def gate_voltage(self, region: GateRegion) -> float:
        return self.system.gate_voltages[region.index]

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): the next step re-solves; the last converged state stays the continuation
        start (one ramp of the sweep step instead of a cold solve); a transient starts again from the stationary state
        at the next step's time; the probe samples are cleared."""
        self._dirty = True
        self.integrator = None
        self._forget_ramp()
        self._generation_factors = None
        if self.circuit is not None:
            self.circuit.reset()
        for probe in self.probes:
            probe.times.clear()
            probe.values.clear()

    def _forget_ramp(self) -> None:
        """No running transient: the next solve takes the last lattice temperature whole, on its own density scale."""
        self._temperature_ramp = self._ramp_share = self._temperature_time = self._ramp_inputs = None
        self.system.held_scale = None

    def set_mirror_faces(self, faces) -> None:
        """Mirror planes of the model on the window edge (core.mirror.mirror_faces: EM mirror faces, symmetry feature
        faces; the insulating outer face there is the even mirror): contact currents and gate charges of a region
        whose held cells reach one count its image too (x 2 per face)."""
        self.mirror_faces = self.system.mirror_faces = frozenset(faces)

    def contact_currents(self, region: ContactRegion):
        """(electron, hole) current [current_unit] out of the contact into the domain, from the last solve; x
        mirror_factor of its held cells (the unfolded structure's)."""
        self._require_solve(region.name)
        system = self.system
        factor = self.mirror_factor(system.contact_cells & (system.contact_index == region.index))
        electron, hole = system.contact_currents(region.index)
        return electron * factor, hole * factor

    def contact_current_gross(self, region: ContactRegion) -> float:
        """Gross [current_unit] of the contact's SG drift / diffusion parts (system.contact_current_gross) x
        mirror_factor."""
        self._require_solve(region.name)
        system = self.system
        factor = self.mirror_factor(system.contact_cells & (system.contact_index == region.index))
        return system.contact_current_gross(region.index) * factor

    def contact_current_error(self, region: ContactRegion) -> float:
        """Estimated numerical error [current_unit] of the contact's current (terminal_currents) x mirror_factor."""
        self._require_solve(region.name)
        system = self.system
        factor = self.mirror_factor(system.contact_cells & (system.contact_index == region.index))
        return float(system.terminal_currents().error[region.index]) * factor

    def gate_charge(self, region: GateRegion) -> float:
        """Free charge [charge_unit] on the gate (its outward D flux) from the last solve; x mirror_factor of its held
        cells."""
        self._require_solve(region.name)
        system = self.system
        factor = self.mirror_factor(system.gate_cells & (system.gate_index == region.index))
        return system.gate_charge(region.index) * factor

    def mirror_factor(self, member) -> float:
        """core.mirror.touch_factor of the mirror faces reached by the held sites `member` (bool per site of the last
        solve): a held region touching a plane joins its image there."""
        if not self.mirror_faces:
            return 1.0
        return touch_factor(self.mirror_faces, self._touched_faces(member))

    def _touched_faces(self, member) -> set:
        """Mirror faces whose window edge cell layer holds a `member` cell (flat window index i * wy + j; 3D (i * wy +
        j) * wz + k)."""
        grid = np.asarray(member, dtype=bool).reshape(self.system.shape)
        touched = set()
        for face in self.mirror_faces:
            layer = [slice(None)] * grid.ndim
            layer['xyz'.index(face[0])] = 0 if face.endswith('lo') else -1
            if bool(grid[tuple(layer)].any()):
                touched.add(face)
        return touched

    @property
    def current_unit(self) -> str:
        """Unit of contact currents: 'A/m' per unit z length, 'A' of the whole ring when axisymmetric or in 3D."""
        return 'A' if self.axisymmetric or self.dimensions == 3 else 'A/m'

    @property
    def charge_unit(self) -> str:
        """Unit of gate charges: 'C/m' per unit z length, 'C' of the whole ring when axisymmetric or in 3D."""
        return 'C' if self.axisymmetric or self.dimensions == 3 else 'C/m'

    # --- reporting ----------------------------------------------------------------

    def scalars(self) -> dict:
        """current_<contact> (electron + hole, current_unit) and charge_<gate> (charge_unit) of the last solve, the
        unfolded structure's under mirror planes (contact_currents / gate_charge), the THERMAL_SCALARS with
        temperature_laws, the LIGHT_SCALARS of a light_emission, the WELL_SCALARS of a quantum_well, the
        GEIGER_SCALARS of a geiger_mode and the ILLUMINATION_SCALARS of each illumination; {} before one."""
        if self.n_solves == 0:
            return {}
        if self.integrator is not None and self.integrator.record.times:   # transient: conduction + displacement
            values = {f'{CONTACT_CURRENT_PREFIX}{region.name}': float(self.transient_terminal(region.name)[1][-1])
                      for region in self.contacts}
        else:
            values = {f'{CONTACT_CURRENT_PREFIX}{region.name}': float(sum(self.contact_currents(region)))
                      for region in self.contacts}
        values.update({f'{GATE_CHARGE_PREFIX}{region.name}': float(self.gate_charge(region)) for region in self.gates})
        if self.temperature_laws:
            local = self.system.site_temperature
            hottest = (self.temperature if local is None else float(np.max(local[self.system.semiconductor])))
            heat, _ = self.system.heat_power()
            factor = touch_factor(self.mirror_faces, self.mirror_faces) if self.mirror_faces else 1.0
            delivered = self.system.terminal_power()[0] if self.integrator is None else self._transient_power()[1]
            values.update(zip(THERMAL_SCALARS, (hottest, factor * float(np.sum(heat)), factor * delivered)))
        if self.system.light is not None:
            report = self.light_report()
            values.update({f'{prefix}{self.light_name}': float(report[LIGHT_SCALARS[prefix]])
                           for prefix in light_scalar_prefixes(self.system.light.mode, self.system.light.travelling)})
        if self.system.well is not None:
            report = self.system.well.report()
            values.update({f'{prefix}{self.well_name}': float(report[key]) for prefix, key in WELL_SCALARS.items()})
        if self.system.geiger is not None:
            report = self.geiger_report()
            values.update({f'{prefix}{self.geiger_name}': report[key] for prefix, key in GEIGER_SCALARS.items()
                           if key in report})
        for lit in self.illuminations:
            report = lit.report(self.system)
            values.update({f'{prefix}{lit.name}': report[key] for prefix, key in ILLUMINATION_SCALARS.items()})
        if self._surfaces:
            totals = self.system.surface_totals()
            factor = ELEMENTARY_CHARGE * (touch_factor(self.mirror_faces, self.mirror_faces) if self.mirror_faces
                                          else 1.0)
            for feature in self._surfaces:
                for prefix, total in zip(SURFACE_SCALARS.get(feature.kind, ()), totals.get(feature.name, ())):
                    values[f'{prefix}{feature.name}'] = factor * total
        return values

    # --- self-heating ---------------------------------------------------------------------------------------------

    def enable_heat_source(self, peltier, radiative_escape=0.0) -> None:
        """heat_density(radiative_escape, peltier) will be read (the self-heating coupling); peltier: with the Peltier
        part, which needs N_c, N_v in every semiconductor cell (carrier_models: thermopower). A transient sums the heat
        of its steps for one reader."""
        self.system.absolute_bands = self.system.absolute_bands or bool(peltier)
        self._heat_readers.append((float(radiative_escape), bool(peltier)))
        self._dirty = True

    def heat_density(self, radiative_escape=0.0, peltier=True):
        """Heat [W/m^3] of the last solve (system.heat_power) as a full-grid / per-element float32 array of xp (0 in the
        PML ring). Its integral + the escaping light against sum(I V): a runtime warning when they differ (a solve that
        is not converged, or terms outside the balance). Transient: the mean heat since the last call (energy over
        time: a heat solver that holds it over its step takes up exactly the energy of the carriers' steps), None when
        no step was taken since; RuntimeError unless enable_heat_source announced these options."""
        self._require_solve('heat source')
        if self.integrator is not None:
            return self._mean_heat_density((float(radiative_escape), bool(peltier)))
        heat, light = self.system.heat_power(radiative_escape, peltier)
        delivered, scale = self.system.terminal_power()
        total = float(np.sum(heat)) + light
        if not abs(total - delivered) <= _BALANCE_TOLERANCE * abs(delivered) + _BALANCE_ROUND_OFF * scale:
            self._warn_balance()
        return self._heat_field(heat)

    def _warn_balance(self) -> None:
        if _BALANCE_TEXT not in self.runtime_warnings:
            self.runtime_warnings.append(_BALANCE_TEXT)

    def _mean_heat_density(self, options):
        """heat_density of a running transient. The balance of its last step: heat + light = sum(I V) of the conduction
        currents - the power the carriers and the field store (system.storage_power)."""
        if self._heat_readers != [options]:
            raise RuntimeError(f"drift_diffusion '{self.name}': the heat of a transient is summed for the one reader "
                               f'enable_heat_source announced ({self._heat_readers or "none"}), not for {options}')
        if self._heat_energy is None:
            return None
        mean = self._heat_energy / (self._heat_time - self._heat_start)
        self._heat_energy, self._heat_start = None, self._heat_time
        history = self.integrator.history
        if history[-1].rate is not None and len(history) > 1:
            heat, light = self.system.heat_power(options[0])
            stored, stored_scale = self.system.storage_power(history[-1].rate)
            delivered = self._transient_power()[0]
            _, scale = self.system.terminal_power()
            # Newton leaves up to its tolerance of the carriers open, per step
            carriers = self.system.storage_power(history[-1].stored)[1] / (history[-1].t - history[-2].t)
            allowed = (_BALANCE_TOLERANCE * max(abs(delivered), stored_scale) + _BALANCE_ROUND_OFF * scale
                       + self.system.tolerance * carriers)
            if not abs(float(np.sum(heat)) + light - delivered + stored) <= allowed:
                self._warn_balance()
        return self._heat_field(mean)

    def _heat_field(self, site_heat):
        """Site heat [W/m; W] -> W/m^3 on the full grid."""
        density = self.xp.zeros(self.grid_shape, dtype=DTYPE)
        density[self.window] = self.xp.asarray((site_heat / self.system.cell_area).reshape(self.window_shape),
                                               dtype=DTYPE)
        return density

    def warm_start_fields(self) -> dict:
        """Host copy of the last converged state (study warm_start: the next sweep value continues from it); {} before
        a solve."""
        return self.system.converged_state() or {}

    def seed_warm_start(self, fields) -> tuple:
        """Continue the next solve from warm_start_fields() of another build (same sites, contacts and gates; else a
        cold start); seeds no state slot (the fields come from the solve)."""
        if self.system.seed_converged_state(fields):
            self._dirty = True
        return ()

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---
    def solution_state(self, materials=False) -> dict:
        """Host copies of every output field (the renderer reads only them: no material array, so `materials` adds
        nothing); the Newton continuation state is never read, so it stays the live one."""
        return {'fields': host_copies(self.fields)}

    def restore_solution(self, state) -> None:
        """Write a solution_state back in place."""
        write_host_copies(self.fields, state['fields'])

    @property
    def host_factor_bytes(self):
        """Host bytes of the last host factorisation (SuperLU, MUMPS or PARDISO; None before one, with cusolver_qr or
        cuDSS)."""
        return self.system.host_factor_bytes

    def work_counters(self) -> dict:
        """Newton work (summary 'solvers' physics counters); the factorisations are the 'linear' role's record, or added
        here for a private (script) solver."""
        system = self.system
        counters = {'newton_iterations': system.newton_iterations, 'continuation_steps': system.continuation_steps,
                    'cold_starts': system.cold_starts, 'rejected_predictions': system.rejected_predictions,
                    'chord_steps': system.chord_steps, 'solve_seconds': self._solve_seconds}
        if self.integrator is not None:   # a transient run
            counters.update(self.integrator.counters())
        if self.system.circuit_drive is not None:
            counters['circuit_rounds'] = self.system.circuit_drive.rounds   # one factorisation each
        if self.small_signal_points or self._small_signal_seconds:   # a frequency_response study
            counters.update(small_signal_frequencies=len(self.small_signal_points),
                            small_signal_seconds=self._small_signal_seconds)
        if self._owns_linear_solver:
            counters.update(self.linear_solver.work_counters())
        return counters

    def solve_summary(self) -> str:
        """One log line: back end, unknowns, Newton work and the last factor size (cuDSS: factorisations and plans)."""
        counters = self.linear_solver.work_counters()
        factor = '' if self.host_factor_bytes is None else f', last factor {format_bytes(self.host_factor_bytes)}'
        if 'cudss_plans' in counters:
            factor = (f", {counters['factorizations']} cuDSS factorisations on {counters['cudss_plans']} plan(s), "
                      f"last factor {format_bytes(counters['cudss_factor_device_bytes'])} on the GPU")
        back_end = counters['back_end'] or self.linear_solver.back_end_choice
        return (f'{back_end}, {self._unknowns_per_site * self.system.n_cells:,} unknowns, '
                f'{self.n_solves} solves, {self.system.newton_iterations} Newton iterations, '
                f'{self.system.continuation_steps} continuation steps{factor}')

    # --- internals ------------------------------------------------------------

    def _solve(self):
        if not self._finalized:
            self.finalize()
        self.release_small_signal()   # linearised about the previous DC state
        start = time.perf_counter()
        self._set_system_inputs()
        self.system.solve()
        self._write_outputs()
        self.n_solves += 1
        self._dirty = False
        self._solve_seconds += time.perf_counter() - start

    def _set_system_inputs(self) -> None:
        """system.set_inputs of the window materials and generation (the coupled slot + generation_ext)."""
        window = self.window
        host_materials = self._host_materials()
        # float32 window copies to the host, summed there in float64 (no device float64 temporaries beside a kept factor)
        generation = self._coupled_generation() + to_host(self.fields['generation_ext'][window]).astype(np.float64)
        self._prepare_light()
        self._place_wells()
        self._set_inputs_at_temperature(host_materials, generation.ravel())
        self._set_circuit_scale()

    def _coupled_generation(self):
        """The coupled generation on the host window, float64; 0 in the start state of a transient that a coupling
        lights during its steps (driven_slots): the light comes on with the first step."""
        generation = to_host(self.fields[GENERATION_SLOT][self.window]).astype(np.float64)
        return np.zeros_like(generation) if self._starts_dark else generation

    def _host_materials(self) -> dict:
        """{material array: flat window float64} of the arrays the system reads."""
        materials = self.domain.materials
        return {name: to_host(getattr(materials, name)[self.window]).astype(np.float64).ravel()
                for name in self._material_names()}

    def _set_inputs_at_temperature(self, host_materials, generation) -> None:
        """system.set_inputs at the coupled lattice temperature: the last one that arrived, in a running transient the
        one the carriers are at (_apply_ramp). A transient keeps the host inputs for the stages of its ramps."""
        if self.integrator is None:
            self.system.lattice_temperature = self._lattice_window(host_materials['n_intrinsic'])
        if self.transient and self.temperature_laws:
            self._ramp_inputs = (host_materials, generation)
        self.system.set_inputs(host_materials, generation, self.thermal_voltage)

    def _write_outputs(self) -> None:
        """The output fields of the system's last state (window, edge-extended into the PML ring)."""
        window = self.window
        for name, values in self.system.outputs().items():
            self.fields[name][window] = self.xp.asarray(values, dtype=DTYPE)
        for destination, source in self._pml_copies:
            self.xp.copyto(destination, source)

    def _check_first_prepare(self):
        """RuntimeError on a second prepare: a new system would drop the doping, contacts and gates the features wrote
        into it (self.contacts / gates would keep stale indices)."""
        if self.system is not None:
            raise RuntimeError(f"drift_diffusion '{self.name}': prepare runs once (from __init__); a re-prepare would "
                               'need every feature applied again')

    def _host_window_mask(self, mask, label):
        """numpy bool window view of a full-grid mask; ValueError for another shape."""
        return np.array(to_host(self._device_window_mask(mask, label)))

    def _device_window_mask(self, mask, label='mask'):
        """bool window mask on the run backend of a full-grid mask; ValueError for another shape."""
        mask = self.xp.asarray(mask)
        if mask.shape != self.grid_shape:
            raise ValueError(f'{label}: mask must be a full-grid {self.grid_shape} boolean array, got shape '
                             f'{mask.shape}')
        return mask[self.window].astype(np.bool_)

    def _device_window_values(self, value, label='value'):
        """Window-shaped float32 array on the run backend (or a 0-d one of a scalar) of a scalar, a full-grid array, a
        3D (nx, ny, 1) layer (BuildContext.eval_field of x, y: broadcast along z) or a BoxValues (0 outside its box:
        callers read it under a mask inside the box); ValueError for another shape."""
        xp = self.xp
        if isinstance(value, BoxValues):
            window = xp.zeros(self.window_shape, dtype=DTYPE)
            target, source = value.window_part(self.window)
            window[target] = source
            return window
        value = xp.asarray(value, dtype=DTYPE)
        if value.ndim == 0 or value.shape == self.grid_shape:
            return value if value.ndim == 0 else value[self.window]
        if self.dimensions == 3 and value.shape == self.grid_shape[:2] + (1,):
            return xp.broadcast_to(value[self.window[0], self.window[1], :], self.window_shape)
        raise ValueError(f"drift_diffusion '{self.name}': {label} must be a scalar or a full-grid {self.grid_shape} "
                         f'array, got shape {value.shape}')

    def _host_window_values(self, value):
        """float64 window array of a full-grid array (3D also a layer or a BoxValues), or the float of a scalar."""
        if isinstance(value, BoxValues) or getattr(value, 'ndim', 0):
            return np.array(to_host(self._device_window_values(value)), dtype=np.float64)
        return float(value)

    def _require_solve(self, feature_name):
        if self.n_solves == 0:
            raise RuntimeError(f"drift_diffusion '{self.name}': the result of '{feature_name}' needs a solve first")
